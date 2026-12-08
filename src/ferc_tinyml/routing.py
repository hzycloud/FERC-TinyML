"""EEFP-related HAR adaptation. Stop probability is NOT correctness probability."""
import math
import time

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn

from .models import evidence_stats

METHODS = ('max_probability', 'entropy', 'evidential_mass', 'eefp')


def stop_targets(outputs, labels):
    """Offline only: current correct OR no later correct; shape [N, exits]."""
    correct = torch.stack([e.argmax(1) == labels for e in outputs], dim=1)
    targets = [correct[:, i] | ~correct[:, i+1:].any(dim=1) for i in range(correct.shape[1])]
    return torch.stack(targets, dim=1).float()


def history_features(probabilities, top_k=3):
    """Select classes using current probabilities, align past on same indices."""
    indices = probabilities[-1].topk(top_k, dim=1).indices
    return torch.cat([p.gather(1, indices) for p in probabilities], dim=1)


class FailureRouter(nn.Module):
    def __init__(self, classes=6, top_k=3, hidden=8):
        super().__init__()
        if not 1 <= top_k <= classes or hidden < 1:
            raise ValueError('Invalid router dimensions')
        self.spec = dict(classes=classes, top_k=top_k, hidden=hidden)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(top_k*(i+1),hidden), nn.ReLU(),
                                                 nn.Linear(hidden,1)) for i in range(2)])

    def forward(self, history):
        i = len(history)-1
        if i not in (0,1):
            raise ValueError('No learned gate at final/unvisited exit')
        return self.heads[i](history_features(history,self.spec['top_k'])).squeeze(1)

    def gate_macs(self, exit_index):
        return self.spec['top_k']*(exit_index+1)*self.spec['hidden'] + self.spec['hidden']


def score_auc(scores, binary_labels):
    scores = torch.as_tensor(scores).detach().cpu().numpy().reshape(-1)
    labels = torch.as_tensor(binary_labels).detach().cpu().numpy().reshape(-1)
    if len(scores) != len(labels) or not np.isfinite(scores).all() or not np.isin(labels,[0,1]).all():
        raise ValueError('AUROC requires finite scores and binary labels')
    positive, negative = int(labels.sum()), int((labels==0).sum())
    if not positive or not negative:
        return None
    ranks = rankdata(scores.astype(np.float64), method='average')
    return float((ranks[labels==1].sum()-positive*(positive+1)/2)/(positive*negative))


def stopping_score(evidence, history, method, router):
    if method == 'eefp':
        return torch.sigmoid(router(history))
    if method == 'max_probability':
        return history[-1].max(dim=1).values
    if method == 'entropy':
        p = history[-1]
        return 1 + (p*p.log()).sum(dim=1)/math.log(p.shape[1])
    if method == 'evidential_mass':
        return 1-evidence_stats(evidence)['mass']
    raise ValueError(f'Unknown scoring method {method}')


@torch.inference_mode()
def route_failure(model, router, x, method, threshold, budget, accept_mass=.4):
    if x.shape != (1,model.spec['in_channels'],model.spec['window']):
        raise ValueError('Require one correctly shaped sample')
    if method not in METHODS or not 0 <= threshold <= 1 or not 0 <= accept_mass <= 1:
        raise ValueError('Invalid route method or threshold')
    costs = model.cost_profile()
    if not np.isfinite(budget) or budget < costs[0]:
        raise ValueError('budget cannot reach first exit')
    history, overhead_ns, gate_macs, gate_calls = [], 0, 0, 0
    for i,evidence in enumerate(model.iter_exits(x)):
        stats = evidence_stats(evidence)
        history.append(stats['probabilities'])
        score = None
        if i < 2:
            start = time.perf_counter_ns()
            score = float(stopping_score(evidence,history,method,router).item())
            overhead_ns += time.perf_counter_ns()-start
            if method == 'eefp':
                gate_calls += 1
                gate_macs += router.gate_macs(i)
        if i == 2 or score > threshold or costs[i+1] > budget:
            mass = float(stats['mass'].item())
            return dict(exit=i, evidence=evidence, prediction=int(evidence.argmax(1).item()),
                        uncertainty=mass, accepted=mass<=accept_mass, stop_score=score,
                        macs=costs[i], gate_macs=gate_macs, total_macs=costs[i]+gate_macs,
                        gate_calls=gate_calls, scoring_ns=overhead_ns)
