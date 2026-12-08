"""Executable, explicitly adapted external selective-inference baselines."""
import math

import numpy as np
import torch
from torch import nn

from .cic import upper_bound


def _probabilities(values):
    values = np.asarray(values, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError('Probabilities must be a finite nonnegative matrix')
    sums = values.sum(axis=1)
    if np.any(sums <= 0) or not np.allclose(sums, 1., atol=1e-6):
        raise ValueError('probabilities rows must sum to one')
    return values


def normalized_entropy(probabilities):
    probabilities = _probabilities(probabilities)
    logs = np.zeros_like(probabilities)
    positive = probabilities > 0
    logs[positive] = np.log(probabilities[positive])
    return -(probabilities * logs).sum(axis=1) / math.log(
        probabilities.shape[1])


def branchynet_route(probabilities, costs, thresholds):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 3:
        raise ValueError('Probabilities must have exits x samples x classes shape')
    exits, samples, classes = probabilities.shape
    if exits < 2 or samples < 1 or classes < 2:
        raise ValueError('At least two exits, one sample and two classes are required')
    for exit_probabilities in probabilities:
        _probabilities(exit_probabilities)
    costs = np.asarray(costs, dtype=np.float64)
    if (
        costs.shape != (exits,)
        or not np.isfinite(costs).all()
        or np.any(costs < 0)
        or np.any(np.diff(costs) < 0)
    ):
        raise ValueError('Costs must align with nondecreasing exits')
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (exits,) or not np.isfinite(thresholds).all():
        raise ValueError('One finite entropy threshold is required per exit')
    entropy = np.stack([normalized_entropy(values) for values in probabilities])
    predictions_by_exit = probabilities.argmax(axis=2)
    selected_exit = np.full(samples, exits - 1, dtype=np.int64)
    active = np.ones(samples, dtype=bool)
    for exit_index in range(exits - 1):
        stop = active & (entropy[exit_index] <= thresholds[exit_index])
        selected_exit[stop] = exit_index
        active[stop] = False
    rows = np.arange(samples)
    return {
        'exit_count': exits,
        'exits': selected_exit,
        'predictions': predictions_by_exit[selected_exit, rows],
        'stop_scores': entropy[selected_exit, rows],
        'backbone_macs': costs[selected_exit].astype(np.int64),
    }


class SelectiveGate(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        if feature_count < 1:
            raise ValueError('feature_count must be positive')
        self.feature_count = int(feature_count)
        self.linear = nn.Linear(self.feature_count, 1)

    def forward(self, features):
        features = torch.as_tensor(features, dtype=torch.float32)
        if features.ndim != 2 or features.shape[1] != self.feature_count:
            raise ValueError('Unexpected selective-gate feature shape')
        return self.linear(features).squeeze(1)


def fit_selectivenet_style(features, labels, coverage, epochs=80,
                           learning_rate=.01, seed=42):
    """Fit a coverage-constrained post-hoc selection head on frozen features."""
    features = torch.as_tensor(features, dtype=torch.float32).detach().clone()
    labels = torch.as_tensor(labels, dtype=torch.long).detach().clone()
    if features.ndim != 2 or labels.shape != (len(features),) or len(features) < 2:
        raise ValueError('Features and labels must form a nonempty matrix')
    if not torch.isfinite(features).all():
        raise ValueError('Features must be finite')
    if not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError('coverage must be in (0,1]')
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be positive')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive')
    correct = (labels == labels).float()
    # The caller passes a terminal prediction score in feature column zero when
    # correctness is available. For a generic differentiable proxy, positives
    # are supplied by ``labels``: label 1 means correct selected, label 0 wrong.
    if not torch.isin(labels, torch.tensor([0, 1])).all():
        raise ValueError('Selective adaptation labels must be correctness bits')
    torch.manual_seed(seed)
    model = SelectiveGate(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    positive = float(labels.sum())
    negative = float(len(labels) - positive)
    pos_weight = torch.tensor(
        min(max(negative / positive if positive else 1., .25), 10.))
    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels.float(), pos_weight=pos_weight)
        coverage_penalty = (torch.sigmoid(logits).sum() / len(labels)
                            - float(coverage)) ** 2
        total = loss + coverage_penalty
        total.backward()
        optimizer.step()
        history.append({
            'epoch': epoch + 1,
            'selection_loss': float(total.detach()),
        })
    model.eval()
    return model, {
        'status': 'COMPLETED',
        'method': 'SelectiveNet-style HAR adaptation',
        'labeled_data_role': 'router_fit',
        'coverage_target': float(coverage),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'epochs': history,
        'online_label_access': False,
        'exact_reproduction': False,
    }


@torch.inference_mode()
def selective_scores(model, features):
    model.eval()
    return -model(torch.as_tensor(features, dtype=torch.float32)).numpy()


def fit_last_layer_laplace(features, labels, epochs=100,
                           prior_precision=.1, seed=42,
                           base_weights=None, base_biases=None):
    """Fit a linear classifier then a diagonal Gaussian last-layer posterior."""
    features = torch.as_tensor(features, dtype=torch.float32).detach().clone()
    labels = torch.as_tensor(labels, dtype=torch.long).detach().clone()
    if features.ndim != 2 or labels.shape != (len(features),) or len(features) < 2:
        raise ValueError('Features and labels must form a nonempty matrix')
    if not torch.isfinite(features).all():
        raise ValueError('Features must be finite')
    if not np.isfinite(prior_precision) or prior_precision <= 0:
        raise ValueError('prior_precision must be positive')
    classes = int(labels.max()) + 1
    history = []
    if base_weights is not None or base_biases is not None:
        if base_weights is None or base_biases is None:
            raise ValueError('base_weights and base_biases must be supplied together')
        weights = torch.as_tensor(base_weights, dtype=torch.float32)
        biases = torch.as_tensor(base_biases, dtype=torch.float32)
        if weights.shape != (classes, features.shape[1]):
            raise ValueError('Frozen terminal weights have incompatible shape')
        if biases.shape != (classes,):
            raise ValueError('Frozen terminal biases have incompatible shape')
        base_fit = 'frozen_terminal_head'
    else:
        torch.manual_seed(seed)
        linear = nn.Linear(features.shape[1], classes)
        optimizer = torch.optim.Adam(linear.parameters(), lr=.05)
        for epoch in range(epochs):
            linear.train()
            optimizer.zero_grad(set_to_none=True)
            probabilities = torch.softmax(linear(features), dim=1)
            loss = torch.nn.functional.nll_loss(
                torch.log(probabilities.clamp_min(1e-12)), labels)
            loss.backward()
            optimizer.step()
            history.append({'epoch': epoch + 1, 'loss': float(loss.detach())})
        linear.eval()
        weights = linear.weight.detach()
        biases = linear.bias.detach()
        base_fit = 'router_fit_optimum'
    with torch.no_grad():
        probabilities = torch.softmax(features @ weights.T + biases, dim=1)
        x_aug = torch.cat([
            features, torch.ones(len(features), 1)], dim=1)
        fisher = torch.zeros(
            (classes, features.shape[1] + 1), dtype=features.dtype)
        for class_index in range(classes):
            fisher[class_index] = (
                probabilities[:, class_index].unsqueeze(1) * x_aug ** 2
            ).sum(dim=0)
        variance = 1. / (
            fisher[:, :features.shape[1]].numpy() + float(prior_precision))
        weights = weights.numpy()
        biases = biases.numpy()
    posterior = {
        'weights': weights,
        'biases': biases,
        'weight_variance': variance,
        'prior_precision': float(prior_precision),
        'seed': int(seed),
    }
    return posterior, {
        'status': 'COMPLETED',
        'method': 'last-layer Laplace HAR adaptation',
        'posterior': 'diagonal_gaussian_last_layer',
        'base_fit': base_fit,
        'parameter_count': int(weights.size + biases.size),
        'epochs': history,
        'online_label_access': False,
        'exact_reproduction': False,
    }


def laplace_scores(posterior, features, samples=32):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError('Features must be a nonempty finite matrix')
    weights = np.asarray(posterior['weights'], dtype=np.float64)
    biases = np.asarray(posterior['biases'], dtype=np.float64)
    variance = np.asarray(posterior['weight_variance'], dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != features.shape[1]:
        raise ValueError('Posterior and features have incompatible dimensions')
    if biases.shape != (weights.shape[0],) or variance.shape != weights.shape:
        raise ValueError('Invalid posterior parameters')
    if not isinstance(samples, int) or samples < 1:
        raise ValueError('samples must be positive')
    rng = np.random.default_rng(int(posterior.get('seed', 0)))
    probability_sum = np.zeros((len(features), len(weights)))
    for _ in range(samples):
        noisy_weights = weights + rng.normal(
            scale=np.sqrt(variance), size=variance.shape)
        logits = features @ noisy_weights.T + biases
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probability_sum += probabilities
    mean = probability_sum / samples
    prediction = (features @ weights.T + biases).argmax(axis=1)
    map_probability = mean[np.arange(len(features)), prediction]
    return prediction, 1. - map_probability


def sgr_threshold(confidences, correct, risk=.1, delta=.05):
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.int64)
    if (
        confidences.ndim != 1
        or correct.shape != confidences.shape
        or not len(confidences)
        or not np.isfinite(confidences).all()
        or np.any(confidences < 0)
        or np.any(confidences > 1)
        or not np.isin(correct, (0, 1)).all()
    ):
        raise ValueError('Confidences and binary correctness must align')
    if not np.isfinite(risk) or not 0 < risk < 1:
        raise ValueError('risk must be in (0,1)')
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must be in (0,1)')
    steps = []
    selected_threshold = None
    for threshold in np.unique(np.concatenate(([0.], confidences))):
        accepted = confidences >= threshold
        n = int(accepted.sum())
        errors = int((1 - correct[accepted]).sum())
        bound = upper_bound(errors, n, delta, 'cp')
        steps.append({
            'threshold': float(threshold),
            'n': n,
            'm': errors,
            'upper_bound': bound,
            'certified': bool(bound <= risk),
        })
        if bound <= risk:
            selected_threshold = float(threshold)
            break
    return {
        'method': 'SGR selective classification adaptation',
        'threshold': selected_threshold,
        'confidence_threshold': selected_threshold,
        'score_threshold': (
            None if selected_threshold is None else 1. - selected_threshold),
        'null': selected_threshold is None,
        'risk': float(risk),
        'delta': float(delta),
        'steps': steps,
        'risk_certificate_applicable_to_har': False,
    }
