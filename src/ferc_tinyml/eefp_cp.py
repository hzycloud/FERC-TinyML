"""EEFP-inspired correction of online conformal risk scores.

The learner predicts whether another exit can repair a current error. Online
features are constructed from the current exit and earlier exits only. Future
exit correctness is used solely to create offline training targets.
"""
from dataclasses import dataclass
import math

import numpy as np

from .conformal import dirichlet_probabilities, prediction_sets


FEATURE_NAMES = (
    'base_nonconformity',
    'normalized_entropy',
    'evidence_ignorance',
    'set_size_fraction',
    'singleton_set',
    'top1_top2_margin',
    'previous_base_nonconformity',
    'relative_continuation_cost',
    'relative_remaining_budget',
)


def _as_numpy(values):
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def _validate_costs(costs, budget):
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 1 or len(costs) < 2:
        raise ValueError('At least two exit costs are required')
    if not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError('Costs must be finite and nonnegative')
    if np.any(np.diff(costs) < 0):
        raise ValueError('Cumulative exit costs must be nondecreasing')
    if not np.isfinite(budget) or budget < costs[0]:
        raise ValueError('Budget cannot reach the first exit')
    return costs


def build_online_features(exit_evidence, qhats, costs, budget):
    """Build one feature row per exit using only current and past information."""
    evidence = [_as_numpy(values) for values in exit_evidence]
    if len(evidence) < 2:
        raise ValueError('At least two exits are required')
    shape = evidence[0].shape
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 2:
        raise ValueError('Each evidence tensor must be nonempty samples x classes')
    if any(values.shape != shape for values in evidence):
        raise ValueError('All exits must have matching evidence shapes')
    if any(not np.isfinite(values).all() for values in evidence):
        raise ValueError('Evidence must be finite')
    qhats = np.asarray(qhats, dtype=np.float64)
    if qhats.shape != (len(evidence),):
        raise ValueError('One qhat is required for each exit')
    if not np.isfinite(qhats).all() or np.any(qhats < 0) or np.any(qhats > 1):
        raise ValueError('Conformal qhat values must be in [0, 1]')
    costs = _validate_costs(costs, budget)
    if len(costs) != len(evidence):
        raise ValueError('One cumulative cost is required for each exit')

    probabilities = [dirichlet_probabilities(values) for values in evidence]
    samples, classes = shape
    features = np.zeros(
        (len(evidence), samples, len(FEATURE_NAMES)), dtype=np.float64)
    sets = np.zeros((len(evidence), samples, classes), dtype=bool)
    base_scores = np.zeros((len(evidence), samples), dtype=np.float64)
    predictions = np.zeros((len(evidence), samples), dtype=np.int64)
    previous_base = np.zeros(samples, dtype=np.float64)
    cost_span = max(float(costs[-1] - costs[0]), 1.0)

    for exit_index, values in enumerate(probabilities):
        current_set = prediction_sets(values, qhats[exit_index])
        current_prediction = values.argmax(axis=1)
        base = 1.0 - values[np.arange(samples), current_prediction]
        entropy = -(
            values * np.log(np.maximum(values, np.finfo(np.float64).tiny))
        ).sum(axis=1) / math.log(classes)
        alpha_sum = evidence[exit_index].sum(axis=1) + classes
        ignorance = classes / alpha_sum
        set_sizes = current_set.sum(axis=1)
        ordered = np.sort(values, axis=1)
        margin = ordered[:, -1] - (
            ordered[:, -2] if classes > 1 else 0.0)

        features[exit_index, :, 0] = base
        features[exit_index, :, 1] = entropy
        features[exit_index, :, 2] = ignorance
        features[exit_index, :, 3] = set_sizes / classes
        features[exit_index, :, 4] = set_sizes == 1
        features[exit_index, :, 5] = margin
        features[exit_index, :, 6] = previous_base
        if exit_index < len(evidence) - 1:
            features[exit_index, :, 7] = (
                costs[exit_index + 1] - costs[exit_index]) / cost_span
        features[exit_index, :, 8] = np.clip(
            (float(budget) - costs[exit_index]) / cost_span, 0.0, 1.0)

        sets[exit_index] = current_set
        base_scores[exit_index] = base
        predictions[exit_index] = current_prediction
        previous_base = base

    if not np.isfinite(features).all():
        raise ValueError('Online features must be finite')
    return {
        'features': features,
        'feature_names': FEATURE_NAMES,
        'probabilities': np.stack(probabilities),
        'prediction_sets': sets,
        'base_scores': base_scores,
        'predictions': predictions,
    }


def future_gain_targets(exit_predictions, labels):
    """Offline target: current exit is wrong and a later exit is correct."""
    predictions = np.asarray(exit_predictions, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if predictions.ndim != 2 or not len(labels) or predictions.shape[1] != len(labels):
        raise ValueError('Predictions require nonempty exits x samples')
    if labels.ndim != 1:
        raise ValueError('Labels must be one-dimensional')
    correct = predictions == labels[None, :]
    future_correct = np.zeros_like(correct, dtype=bool)
    for exit_index in range(predictions.shape[0] - 1):
        future_correct[exit_index] = correct[exit_index + 1:].any(axis=0)
    return (~correct) & future_correct


def cost_adjusted_gain_targets(exit_predictions, labels, costs, cost_weight):
    """Offline target: best future accuracy gain outweighs added normalized cost."""
    predictions = np.asarray(exit_predictions, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if predictions.ndim != 2 or predictions.shape[1] != len(labels):
        raise ValueError('Predictions require exits x nonempty samples')
    costs = np.asarray(costs, dtype=np.float64)
    if costs.shape != (predictions.shape[0],):
        raise ValueError('One cumulative cost is required for each exit')
    if (
        not np.isfinite(costs).all()
        or np.any(costs < 0)
        or np.any(np.diff(costs) <= 0)
    ):
        raise ValueError('Cumulative costs must be finite and strictly increasing')
    if not np.isfinite(cost_weight) or cost_weight < 0:
        raise ValueError('cost_weight must be finite and nonnegative')
    correct = predictions == labels[None, :]
    targets = np.zeros_like(correct, dtype=bool)
    cost_span = float(costs[-1] - costs[0])
    for exit_index in range(predictions.shape[0] - 1):
        future_utility = np.full(
            predictions.shape[1], -np.inf, dtype=np.float64)
        for future_index in range(exit_index + 1, predictions.shape[0]):
            normalized_cost = (
                costs[future_index] - costs[exit_index]) / cost_span
            utility = correct[future_index].astype(np.float64) - (
                cost_weight * normalized_cost)
            future_utility = np.maximum(future_utility, utility)
        current_utility = correct[exit_index].astype(np.float64)
        targets[exit_index] = future_utility > current_utility
    return targets


@dataclass(frozen=True)
class CorrectedScoreSpec:
    exit_count: int
    feature_count: int
    scale: float


def _torch_module():
    import torch
    from torch import nn
    return torch, nn


torch, nn = _torch_module()


class CorrectedScoreModel(nn.Module):
    """One small linear head per nonfinal exit, suitable for later quantization."""

    def __init__(self, exit_count, feature_count, scale=.25):
        super().__init__()
        if not isinstance(exit_count, int) or exit_count < 2:
            raise ValueError('exit_count must be at least two')
        if not isinstance(feature_count, int) or feature_count < 1:
            raise ValueError('feature_count must be positive')
        if not np.isfinite(scale) or not 0 < scale <= .5:
            raise ValueError('Correction scale must be in (0, .5]')
        self.spec = CorrectedScoreSpec(exit_count, feature_count, float(scale))
        self.heads = nn.ModuleList([
            nn.Linear(feature_count, 1) for _ in range(exit_count - 1)
        ])

    def forward(self, exit_index, features):
        if not isinstance(exit_index, int) or not 0 <= exit_index < len(self.heads):
            raise ValueError('The corrected score is defined only before final exit')
        return self.heads[exit_index](features).squeeze(1)

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())


def fit_corrected_score_model(features, targets, epochs=100,
                              learning_rate=.01, seed=42, scale=.25):
    """Fit bounded future-gain corrections on router-fit observations only."""
    torch.manual_seed(seed)
    feature_tensor = torch.as_tensor(features, dtype=torch.float32).detach().clone()
    target_tensor = torch.as_tensor(targets, dtype=torch.float32).detach().clone()
    if feature_tensor.ndim != 3:
        raise ValueError('features must have shape exits x samples x features')
    if target_tensor.shape != feature_tensor.shape[:2]:
        raise ValueError('targets must align with features')
    if feature_tensor.shape[0] < 2 or feature_tensor.shape[1] < 1:
        raise ValueError('features must contain samples for at least two exits')
    if not torch.isfinite(feature_tensor).all() or not torch.isfinite(target_tensor).all():
        raise ValueError('Training arrays must be finite')
    if not torch.isin(target_tensor, torch.tensor([0.0, 1.0])).all():
        raise ValueError('Future-gain targets must be binary')
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive')

    model = CorrectedScoreModel(
        feature_tensor.shape[0], feature_tensor.shape[2], scale=scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    positive_weights = []
    for exit_index in range(feature_tensor.shape[0] - 1):
        positive = float(target_tensor[exit_index].sum())
        negative = float(len(target_tensor[exit_index]) - positive)
        weight = negative / positive if positive > 0 else 1.0
        positive_weights.append(
            torch.tensor(min(max(weight, .25), 10.0), dtype=torch.float32))

    history = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for exit_index, positive_weight in enumerate(positive_weights):
            logits = model(exit_index, feature_tensor[exit_index])
            losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target_tensor[exit_index],
                pos_weight=positive_weight))
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite corrected-score loss')
        loss.backward()
        optimizer.step()
        history.append({
            'epoch': epoch + 1,
            'future_gain_loss': float(loss.detach()),
        })
    model.eval()
    return model, {
        'status': 'COMPLETED',
        'scope': 'EEFP-inspired future-exit-gain correction',
        'spec': {
            'exit_count': model.spec.exit_count,
            'feature_count': model.spec.feature_count,
            'scale': model.spec.scale,
        },
        'feature_names': list(FEATURE_NAMES),
        'parameter_count': model.parameter_count(),
        'parameter_bytes_fp32': model.parameter_count() * 4,
        'positive_rates': [
            float(target_tensor[index].mean())
            for index in range(target_tensor.shape[0] - 1)
        ],
        'pos_weight': [float(value) for value in positive_weights],
        'epochs': history,
        'online_future_information': False,
    }


@torch.inference_mode()
def apply_corrected_scores(model, features, base_scores):
    """Return gain probabilities, bounded deltas and corrected CP scores."""
    feature_tensor = torch.as_tensor(features, dtype=torch.float32)
    base_tensor = torch.as_tensor(base_scores, dtype=torch.float32)
    if feature_tensor.ndim != 3 or base_tensor.shape != feature_tensor.shape[:2]:
        raise ValueError('features and base_scores have incompatible shapes')
    if feature_tensor.shape[0] != model.spec.exit_count:
        raise ValueError('Corrected model exit count differs from features')
    if feature_tensor.shape[2] != model.spec.feature_count:
        raise ValueError('Corrected model feature count differs from features')
    model.eval()
    gain_probability = torch.full_like(base_tensor, float('nan'))
    delta = torch.zeros_like(base_tensor)
    corrected = base_tensor.clone()
    for exit_index in range(feature_tensor.shape[0] - 1):
        logits = model(exit_index, feature_tensor[exit_index])
        gain_probability[exit_index] = torch.sigmoid(logits)
        delta[exit_index] = model.spec.scale * torch.tanh(logits)
        corrected[exit_index] = torch.clamp(
            base_tensor[exit_index] + delta[exit_index], 0.0, 1.0)
    return {
        'gain_probability': gain_probability,
        'delta': delta,
        'corrected_score': corrected,
    }


def simulate_route(scores, exit_predictions, costs,
                   per_sample_budget, threshold,
                   gate_macs_per_call=0):
    """Simulate high-score-means-continue routing under a per-sample budget."""
    scores = np.asarray(scores, dtype=np.float64)
    predictions = np.asarray(exit_predictions, dtype=np.int64)
    if scores.ndim != 2 or predictions.shape != scores.shape:
        raise ValueError('Scores and exit predictions must align')
    if not np.isfinite(scores).all():
        raise ValueError('Scores must be finite')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0, 1]')
    costs = _validate_costs(costs, per_sample_budget)
    if len(costs) != scores.shape[0]:
        raise ValueError('One cost is required for each exit')
    if not isinstance(gate_macs_per_call, int) or gate_macs_per_call < 0:
        raise ValueError('gate_macs_per_call must be a nonnegative integer')

    samples = scores.shape[1]
    exits = np.full(samples, scores.shape[0] - 1, dtype=np.int64)
    active = np.ones(samples, dtype=bool)
    calls = np.zeros(samples, dtype=np.int64)
    for exit_index in range(scores.shape[0] - 1):
        can_continue = costs[exit_index + 1] <= per_sample_budget
        score_calls = active.copy()
        stop = active & ((scores[exit_index] <= threshold) | (not can_continue))
        exits[stop] = exit_index
        active[stop] = False
        calls[score_calls] += 1
    rows = np.arange(samples)
    backbone_macs = costs[exits].astype(np.int64)
    gate_macs = calls * gate_macs_per_call
    return {
        'exit_count': scores.shape[0],
        'exits': exits,
        'route_predictions': predictions[exits, rows],
        'terminal_scores': scores[exits, rows],
        'backbone_macs': backbone_macs,
        'gate_macs': gate_macs.astype(np.int64),
        'total_macs': backbone_macs + gate_macs,
        'score_calls': calls,
    }


def summarize_route(route, labels):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(route['route_predictions'])
    if labels.ndim != 1 or predictions.shape != labels.shape:
        raise ValueError('Route predictions and labels must align')
    correct = predictions == labels
    exit_counts = np.bincount(
        route['exits'], minlength=route['exit_count']).tolist()
    return {
        'overall_accuracy': float(correct.mean()),
        'mean_backbone_macs': float(route['backbone_macs'].mean()),
        'mean_gate_macs': float(route['gate_macs'].mean()),
        'mean_total_macs': float(route['total_macs'].mean()),
        'exit_counts': exit_counts,
        'selective_risk': None,
        'risk_certificate': False,
    }


def select_route_threshold(rows, mean_cost_limit):
    feasible = [
        row for row in rows
        if row['mean_total_macs'] <= mean_cost_limit
    ]
    if not feasible:
        return None
    return min(
        feasible,
        key=lambda row: (
            -row['overall_accuracy'],
            row['mean_total_macs'],
            row['threshold'],
        ),
    )
