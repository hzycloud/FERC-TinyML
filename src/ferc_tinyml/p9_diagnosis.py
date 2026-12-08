"""Read-only diagnostic metrics. No fitting, calibration or policy changes."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _correctness(predictions, labels, costs):
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    costs = np.asarray(costs, dtype=float)
    if predictions.ndim != 2 or labels.shape != (predictions.shape[1],) or not len(labels):
        raise ValueError('Nonempty exits x samples predictions and aligned labels required')
    if costs.shape != (len(predictions),) or not np.isfinite(costs).all() or costs[0] <= 0 or np.any(np.diff(costs) <= 0):
        raise ValueError('Positive strictly increasing exit costs required')
    return predictions == labels[None, :], costs


def exit_diagnostics(predictions, labels, costs, per_sample_budget):
    correct, costs = _correctness(predictions, labels, costs)
    reachable = np.flatnonzero(costs <= per_sample_budget)
    if not len(reachable):
        raise ValueError('Budget cannot reach the first exit')
    last = int(reachable[-1])
    transitions = []
    recoverable = []
    for k in range(len(correct) - 1):
        a, b = correct[k], correct[k + 1]
        counts = {'CC': int((a & b).sum()), 'WC': int((~a & b).sum()),
                  'WW': int((~a & ~b).sum()), 'CW': int((a & ~b).sum())}
        transitions.append({'from_exit': k + 1, 'to_exit': k + 2, 'n': len(a),
                            'counts': counts, 'fractions': {key: value / len(a) for key, value in counts.items()}})
        gain = ~a & correct[k + 1:last + 1].any(axis=0)
        recoverable.append({'exit': k + 1, 'count': int(gain.sum()),
                            'error_count': int((~a).sum()),
                            'fraction_all': float(gain.mean()),
                            'fraction_errors': float(gain.sum() / (~a).sum()) if (~a).any() else None})
    any_correct = correct[:last + 1].any(axis=0)
    selected = np.argmax(correct[:last + 1], axis=0)  # all-wrong -> cheapest exit
    return {'n': len(labels), 'exit_accuracy': correct.mean(axis=1).tolist(),
            'costs_macs': costs.tolist(), 'transitions': transitions, 'recoverable': recoverable,
            'oracle': {'accuracy': float(any_correct.mean()), 'mean_macs': float(costs[selected].mean()),
                       'exit_counts': np.bincount(selected, minlength=len(costs)).tolist(),
                       'all_wrong_fraction': float((~any_correct).mean()),
                       'noncausal_label_informed': True}}


def budget_oracle(predictions, labels, costs, mean_budget):
    correct, costs = _correctness(predictions, labels, costs)
    if not np.isfinite(mean_budget) or mean_budget < costs[0]:
        raise ValueError('Mean budget cannot reach first exit')
    selected = np.zeros(correct.shape[1], dtype=int)
    possible = (~correct[0]) & correct.any(axis=0)
    indices = np.flatnonzero(possible)
    earliest = np.argmax(correct[:, indices], axis=0)
    increments = costs[earliest] - costs[0]
    order = np.argsort(increments, kind='stable')
    spent = np.cumsum(increments[order])
    take = order[spent <= (mean_budget - costs[0]) * correct.shape[1] + 1e-9]
    selected[indices[take]] = earliest[take]
    return {'accuracy': float(correct[selected, np.arange(len(selected))].mean()),
            'mean_macs': float(costs[selected].mean()), 'mean_budget': float(mean_budget),
            'noncausal_label_informed': True, 'router_overhead_excluded': True}


def binary_diagnostics(targets, scores, threshold, inclusive=False):
    y = np.asarray(targets, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError('Finite aligned binary observations required')
    n = len(y)
    positive = int(y.sum())
    pred = s >= threshold if inclusive else s > threshold
    tp = int((pred & y).sum())
    return {'n': n, 'positive_count': positive, 'prevalence': positive / n if n else None,
            'auroc': float(roc_auc_score(y, s)) if 0 < positive < n else None,
            'auprc_ap': float(average_precision_score(y, s)) if 0 < positive < n else None,
            'accuracy': float((pred == y).mean()) if n else None,
            'recall': tp / positive if positive else None,
            'precision': tp / int(pred.sum()) if pred.any() else None,
            'positive_predictions': int(pred.sum()), 'tp': tp,
            'fp': int((pred & ~y).sum()), 'fn': int((~pred & y).sum()),
            'tn': int((~pred & ~y).sum()), 'threshold': float(threshold),
            'threshold_rule': '>=' if inclusive else '>',
            'undefined_reason': 'NO_POSITIVES' if not positive else ('NO_NEGATIVES' if positive == n else None)}


def operating_point(scores, predictions, labels, threshold):
    scores, predictions, labels = map(np.asarray, (scores, predictions, labels))
    if scores.ndim != 1 or scores.shape != predictions.shape or scores.shape != labels.shape or not len(labels):
        raise ValueError('Aligned nonempty scores/predictions/labels required')
    accepted = np.zeros(len(labels), dtype=bool) if threshold is None else scores <= threshold
    error = predictions != labels
    n = int(accepted.sum())
    return {'acceptance': n / len(labels),
            'risk': float(error[accepted].mean()) if n else None,
            'correct_acceptance': float((accepted & ~error).mean()),
            'accepted_count': n, 'accepted_errors': int((accepted & error).sum())}


def freeze_operating_points(scores, predictions, labels, candidate_thresholds, role):
    if role != 'model_select':
        raise ValueError('Diagnostic operating points must use model_select only')
    candidates = [None] + sorted(set(float(t) for t in candidate_thresholds))
    if any(not np.isfinite(t) for t in candidates if t is not None):
        raise ValueError('Finite candidate thresholds required')
    rows = [{'threshold': t, **operating_point(scores, predictions, labels, t)} for t in candidates]
    selected = []
    for target in np.arange(1, 10) / 10:
        # Quantized/tied scores are accepted together. No test quantiles.
        row = min(rows, key=lambda r: (abs(r['acceptance'] - target), r['acceptance']))
        selected.append({'criterion': 'acceptance', 'target': float(target), **row})
    for target in (.01, .025, .05, .075, .1):
        feasible = [r for r in rows if r['risk'] is not None and r['risk'] <= target]
        row = max(feasible, key=lambda r: (r['acceptance'], -r['risk'])) if feasible else rows[0]
        selected.append({'criterion': 'risk', 'target': target, **row})
    return selected


def pareto_mask(rows):
    def valid(row):
        return row['risk'] is not None and row['acceptance'] > 0
    result = []
    for a in rows:
        if not valid(a):
            result.append(False)
            continue
        dominated = any(valid(b) and b['risk'] <= a['risk'] and b['acceptance'] >= a['acceptance']
                        and b['cost'] <= a['cost'] and (b['risk'] < a['risk'] or b['acceptance'] > a['acceptance'] or b['cost'] < a['cost']) for b in rows)
        result.append(not dominated)
    return result
