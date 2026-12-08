"""Split conformal prediction sets for the multi-exit AV evidence heads."""
import math

import numpy as np


def _validate_probabilities(probabilities):
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] < 2:
        raise ValueError('Probabilities require a nonempty samples x classes matrix')
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Probabilities must be finite and positive')
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError('Probabilities must sum to one for every sample')
    return values


def _validate_labels(labels, samples, classes):
    values = np.asarray(labels, dtype=np.int64)
    if values.shape != (samples,):
        raise ValueError('Labels must be one-dimensional and align with probabilities')
    if np.any(values < 0) or np.any(values >= classes):
        raise ValueError('labels fall outside the probability class range')
    return values


def dirichlet_probabilities(evidence):
    """Convert nonnegative Dirichlet evidence to p = (evidence + 1) / sum."""
    values = np.asarray(evidence, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] < 2:
        raise ValueError('Evidence requires a nonempty samples x classes matrix')
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Evidence must be finite and nonnegative')
    alpha = values + 1.0
    return alpha / alpha.sum(axis=1, keepdims=True)


def split_conformal_quantile(scores, alpha):
    """Return the finite-sample split-conformal quantile with inclusive ties."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError('Conformal scores must be a nonempty vector')
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError('Conformal scores must be finite values in [0, 1]')
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must be in (0, 1)')
    ordered = np.sort(values)
    index = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if index > len(ordered):
        return 1.0
    return float(ordered[index - 1])


def prediction_sets(probabilities, qhat):
    """Build class sets from score <= qhat; threshold ties are included."""
    values = _validate_probabilities(probabilities)
    if not np.isfinite(qhat) or not 0 <= qhat <= 1:
        raise ValueError('qhat must be a finite value in [0, 1]')
    scores = 1.0 - values
    return scores <= float(qhat)


def summarize_prediction_sets(sets, labels):
    """Summarize set-valued coverage and size without implying CIC risk control."""
    values = np.asarray(sets, dtype=bool)
    class_count = values.shape[1] if values.ndim == 2 else 0
    labels_array = _validate_labels(labels, len(values), class_count)
    sizes = values.sum(axis=1)
    return {
        'samples': int(len(values)),
        'coverage': float(values[np.arange(len(values)), labels_array].mean()),
        'mean_size': float(sizes.mean()),
        'median_size': float(np.median(sizes)),
        'singleton_rate': float((sizes == 1).mean()),
        'empty_rate': float((sizes == 0).mean()),
        'all_class_rate': float((sizes == class_count).mean()),
        'risk_certificate': False,
    }


def fit_multiexit_conformal(exit_probabilities, labels, alpha,
                            calibration_role, development_only=False):
    """Fit one split-conformal threshold per exit.

    Final-protocol calls require ``calibration_role='cp_cal'``. A different
    existing role can be used only with ``development_only=True`` and is
    explicitly marked ineligible as final acceptance evidence.
    """
    probabilities = [
        _validate_probabilities(values) for values in exit_probabilities
    ]
    if not probabilities:
        raise ValueError('At least one exit probability matrix is required')
    shape = probabilities[0].shape
    if any(values.shape != shape for values in probabilities):
        raise ValueError('Exit probability matrices must have matching shapes')
    labels_array = _validate_labels(labels, shape[0], shape[1])
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must be in (0, 1)')
    if calibration_role != 'cp_cal' and not development_only:
        raise ValueError(
            "Final conformal calibration requires calibration_role='cp_cal'")

    exits = []
    for exit_index, values in enumerate(probabilities):
        per_class_scores = 1.0 - values
        observed_scores = per_class_scores[np.arange(len(values)), labels_array]
        qhat = split_conformal_quantile(observed_scores, alpha)
        sets = prediction_sets(values, qhat)
        summary = summarize_prediction_sets(sets, labels_array)
        exits.append({
            'exit': exit_index,
            'alpha': float(alpha),
            'qhat': float(qhat),
            'forced_all_classes': bool(
                math.ceil((len(values) + 1) * (1.0 - alpha)) > len(values)),
            'score_mode': 'one_minus_dirichlet_probability',
            'tie_policy': 'score_less_than_or_equal_to_qhat',
            'calibration_summary': summary,
        })
    return {
        'method': 'split_conformal_prediction_sets',
        'score_mode': 'one_minus_dirichlet_probability',
        'calibration_role': calibration_role,
        'development_only': bool(development_only),
        'protocol_eligible': bool(
            calibration_role == 'cp_cal' and not development_only),
        'exchangeability_required': True,
        'coverage_metric': 'prediction_set_coverage',
        'risk_certificate': False,
        'cic_selective_risk_equivalent': False,
        'exits': exits,
    }


def evaluate_multiexit_sets(exit_probabilities, labels, qhats):
    """Evaluate calibrated sets on separate observations."""
    probabilities = [
        _validate_probabilities(values) for values in exit_probabilities
    ]
    if len(probabilities) != len(qhats):
        raise ValueError('One qhat is required for every exit')
    if not probabilities:
        raise ValueError('At least one exit probability matrix is required')
    shape = probabilities[0].shape
    if any(values.shape != shape for values in probabilities):
        raise ValueError('Exit probability matrices must have matching shapes')
    labels_array = _validate_labels(labels, shape[0], shape[1])
    results = []
    for exit_index, (values, qhat) in enumerate(zip(probabilities, qhats)):
        result = summarize_prediction_sets(prediction_sets(values, qhat),
                                           labels_array)
        result.update(exit=exit_index, qhat=float(qhat))
        results.append(result)
    return {
        'metric_scope': 'split_conformal_prediction_set_evaluation',
        'risk_certificate': False,
        'exits': results,
    }
