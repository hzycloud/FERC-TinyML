"""Integer Q15 implementation of the frozen EEFP-CIC policy."""
from functools import lru_cache
import math

import numpy as np

Q15_ONE = 1 << 15


def round_ratio(numerator, denominator):
    """Round a signed integer ratio to nearest, with ties away from zero."""
    numerator = int(numerator)
    denominator = int(denominator)
    if denominator == 0:
        raise ZeroDivisionError('integer ratio has zero denominator')
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


def quantize_q15(value):
    return min(
        Q15_ONE,
        max(-Q15_ONE, round_ratio(int(round(float(value) * Q15_ONE)), 1)),
    )


def linear_q15(features, weights, bias):
    features = np.asarray(features)
    weights = np.asarray(weights)
    if features.shape != weights.shape:
        raise ValueError('features and weights must have equal shape')
    accumulator = int(bias) * Q15_ONE
    accumulator += sum(
        int(feature) * int(weight)
        for feature, weight in zip(features.flat, weights.flat)
    )
    return round_ratio(accumulator, Q15_ONE)


@lru_cache(maxsize=None)
def entropy_lut():
    """Return -q*log2(q/256)*256 for integer q in [0, 256]."""
    values = []
    for q in range(257):
        if q == 0:
            values.append(0)
        else:
            values.append(round(-q * math.log2(q / 256.0) * 256.0))
    return tuple(values)


def _probabilities_q8(alpha):
    alpha = np.asarray(alpha, dtype=np.int64)
    total = int(alpha.sum())
    raw = alpha * 256
    base = raw // total
    remainder = 256 - int(base.sum())
    if remainder:
        order = sorted(
            range(len(alpha)),
            key=lambda index: (-(raw[index] % total), index),
        )
        for index in order[:remainder]:
            base[index] += 1
    return base.astype(np.int64)


def _entropy_q15(alpha):
    probabilities = _probabilities_q8(alpha)
    numerator = sum(entropy_lut()[int(value)] for value in probabilities)
    denominator = round(65536.0 * math.log2(len(alpha)))
    return min(
        Q15_ONE,
        max(0, round_ratio(numerator * Q15_ONE, denominator)),
    )


def build_online_features_q15(
        exit_evidence, qhats_q15, costs, budget,
        evidence_scales_q15=None):
    """Build the frozen nine-feature policy rows without floating arithmetic."""
    evidence = np.asarray(exit_evidence, dtype=np.int64)
    if (
        evidence.ndim != 3
        or evidence.shape[0] < 2
        or evidence.shape[1] < 1
        or evidence.shape[2] < 2
        or np.any(evidence < 0)
    ):
        raise ValueError('evidence must be exits x samples x classes')
    exits, samples, classes = evidence.shape
    qhats = np.asarray(qhats_q15, dtype=np.int64)
    if qhats.shape != (exits,) or np.any(qhats < 0) or np.any(qhats > Q15_ONE):
        raise ValueError('one Q15 qhat is required per exit')
    costs = np.asarray(costs, dtype=np.int64)
    if (
        costs.shape != (exits,)
        or np.any(costs < 0)
        or np.any(np.diff(costs) <= 0)
    ):
        raise ValueError('costs must be strictly increasing per exit')
    budget = int(budget)
    if budget < costs[0]:
        raise ValueError('budget cannot reach the first exit')
    if evidence_scales_q15 is None:
        evidence_scales = np.full(exits, Q15_ONE, dtype=np.int64)
    else:
        evidence_scales = np.asarray(evidence_scales_q15, dtype=np.int64)
        if (
            evidence_scales.shape != (exits,)
            or np.any(evidence_scales <= 0)
        ):
            raise ValueError('one positive Q15 evidence scale is required')

    features = np.zeros((exits, samples, 9), dtype=np.int64)
    probabilities = np.zeros((exits, samples, classes), dtype=np.int64)
    prediction_sets = np.zeros(
        (exits, samples, classes), dtype=bool)
    predictions = np.zeros((exits, samples), dtype=np.int64)
    base_scores = np.zeros((exits, samples), dtype=np.int64)
    previous_base = np.zeros(samples, dtype=np.int64)
    cost_span = max(int(costs[-1] - costs[0]), 1)

    for exit_index in range(exits):
        for sample in range(samples):
            alpha = (
                evidence[exit_index, sample] *
                evidence_scales[exit_index]
                + Q15_ONE
            )
            total = int(alpha.sum())
            probability = np.array([
                round_ratio(int(value) * Q15_ONE, total)
                for value in alpha
            ], dtype=np.int64)
            prediction = int(np.argmax(probability))
            base = max(0, Q15_ONE - int(probability[prediction]))
            ordered = np.sort(probability)
            margin = int(ordered[-1] - ordered[-2])
            current_set = (Q15_ONE - probability) <= qhats[exit_index]
            set_size = int(current_set.sum())
            ignorance = min(
                Q15_ONE,
                round_ratio(
                    classes * Q15_ONE * Q15_ONE,
                    total,
                ),
            )
            features[exit_index, sample] = (
                base,
                _entropy_q15(alpha),
                ignorance,
                round_ratio(set_size * Q15_ONE, classes),
                Q15_ONE if set_size == 1 else 0,
                margin,
                previous_base[sample],
                (
                    round_ratio(
                        int(costs[exit_index + 1] - costs[exit_index])
                        * Q15_ONE,
                        cost_span,
                    )
                    if exit_index < exits - 1
                    else 0
                ),
                min(
                    Q15_ONE,
                    max(
                        0,
                        round_ratio(
                            (budget - int(costs[exit_index])) * Q15_ONE,
                            cost_span,
                        ),
                    ),
                ),
            )
            probabilities[exit_index, sample] = probability
            prediction_sets[exit_index, sample] = current_set
            predictions[exit_index, sample] = prediction
            base_scores[exit_index, sample] = base
            previous_base[sample] = base

    return {
        'features': features,
        'probabilities_q15': probabilities,
        'prediction_sets': prediction_sets,
        'predictions': predictions,
        'base_scores_q15': base_scores,
    }


@lru_cache(maxsize=None)
def tanh_lut_q15():
    """Q15 tanh values from -10 to 10 in steps of 1/8."""
    return tuple(
        min(Q15_ONE - 1, max(
            -Q15_ONE, round(math.tanh(index / 8.0) * Q15_ONE)))
        for index in range(-80, 81)
    )


def tanh_q15(value):
    value = int(value)
    step = Q15_ONE // 8
    if value <= -10 * Q15_ONE:
        return -Q15_ONE
    if value >= 10 * Q15_ONE:
        return Q15_ONE
    index = round_ratio(value + 10 * Q15_ONE, step)
    return int(tanh_lut_q15()[index])


def corrected_score_q15(base_score, logit, scale_q15):
    delta = round_ratio(tanh_q15(logit) * int(scale_q15), Q15_ONE)
    return min(Q15_ONE, max(0, int(base_score) + delta))


def terminal_logit_q15(features, exit_index, weights, bias):
    features = np.asarray(features, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    augmented = np.zeros(len(features) + 3, dtype=np.int64)
    augmented[:len(features)] = features
    augmented[len(features) + int(exit_index)] = Q15_ONE
    return linear_q15(augmented, weights, bias)


def simulate_route_q15(scores, exit_predictions, costs,
                       per_sample_budget, threshold):
    """Apply the frozen high-score-continues route using integer scores."""
    scores = np.asarray(scores, dtype=np.int64)
    predictions = np.asarray(exit_predictions, dtype=np.int64)
    costs = np.asarray(costs, dtype=np.int64)
    if (
        scores.ndim != 2
        or predictions.shape != scores.shape
        or costs.shape != (scores.shape[0],)
        or np.any(np.diff(costs) <= 0)
    ):
        raise ValueError('scores, predictions and costs must align per exit')
    threshold = int(threshold)
    exits = scores.shape[0]
    samples = scores.shape[1]
    route_exits = np.full(samples, exits - 1, dtype=np.int64)
    active = np.ones(samples, dtype=bool)
    calls = np.zeros(samples, dtype=np.int64)
    for exit_index in range(exits - 1):
        can_continue = int(costs[exit_index + 1]) <= int(per_sample_budget)
        score_calls = active.copy()
        stop = active & (scores[exit_index] <= threshold)
        if not can_continue:
            stop = active.copy()
        route_exits[stop] = exit_index
        active[stop] = False
        calls[score_calls] += 1
    rows = np.arange(samples)
    return {
        'exits': route_exits,
        'predictions': predictions[route_exits, rows],
        'scores': scores[route_exits, rows],
        'backbone_macs': costs[route_exits],
        'score_calls': calls,
    }


def terminal_logits_q15(features, exit_indices, weights, bias):
    """Evaluate the shared terminal-risk model for selected exits."""
    features = np.asarray(features, dtype=np.int64)
    exit_indices = np.asarray(exit_indices, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    if (
        features.ndim != 3
        or exit_indices.shape != (features.shape[1],)
        or weights.shape != (features.shape[2] + features.shape[0],)
    ):
        raise ValueError('terminal-risk arrays have incompatible shapes')
    rows = np.arange(features.shape[1])
    selected = features[exit_indices, rows]
    scores = np.empty(features.shape[1], dtype=np.int64)
    for sample, (feature_row, exit_index) in enumerate(
            zip(selected, exit_indices)):
        scores[sample] = terminal_logit_q15(
            feature_row, int(exit_index), weights, bias)
    return scores


def corrected_scores_q15(base_scores, features, weights, biases, scale_q15):
    """Apply bounded per-exit EEFP corrections to the base scores."""
    base_scores = np.asarray(base_scores, dtype=np.int64)
    features = np.asarray(features, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    biases = np.asarray(biases, dtype=np.int64)
    exits = base_scores.shape[0]
    if (
        features.shape[:2] != base_scores.shape
        or weights.shape[0] != exits - 1
        or biases.shape != (exits - 1,)
    ):
        raise ValueError('EEFP correction arrays have incompatible shapes')
    result = base_scores.copy()
    logits = np.zeros_like(base_scores)
    for exit_index in range(exits - 1):
        for sample in range(base_scores.shape[1]):
            logit = linear_q15(
                features[exit_index, sample],
                weights[exit_index],
                biases[exit_index],
            )
            logits[exit_index, sample] = logit
            result[exit_index, sample] = corrected_score_q15(
                base_scores[exit_index, sample], logit, scale_q15)
    return {'scores_q15': result, 'logits_q15': logits}
