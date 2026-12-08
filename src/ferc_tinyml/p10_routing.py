"""P10 causal linear routing and development-only operating-point matching.

Research adaptation, not an exact implementation of the official EEFP method.
Future outputs/labels enter utility_targets only, never causal_exits.
"""
import hashlib
import numpy as np


def require_absent(paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite frozen/partial experiment evidence: {path}')


def utility_targets(predictions, labels, scores, reference_scores, risk=.1):
    predictions, labels = np.asarray(predictions), np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    reference = np.sort(np.asarray(reference_scores, dtype=float).ravel())
    if predictions.ndim != 2 or labels.shape != (predictions.shape[1],) or scores.shape != predictions.shape:
        raise ValueError('Aligned exits x samples required')
    if not len(labels) or not len(reference) or not np.isfinite(scores).all() or not np.isfinite(reference).all() or not 0 < risk < 1:
        raise ValueError('Nonempty finite scores and valid risk required')
    # Midrank keeps tied error scores equivalent, without arbitrary row order.
    percentile = (np.searchsorted(reference, scores, side='left') +
                  np.searchsorted(reference, scores, side='right')) / (2 * len(reference))
    correct = (predictions == labels[None, :]).astype(float)
    penalty = (1 - risk) / risk
    utility = (1 - percentile) * (correct - penalty * (1 - correct)) / penalty
    return np.diff(correct, axis=0), np.diff(utility, axis=0)


def fit_heads(features, targets, ridge, role):
    if role != 'router_fit':
        raise ValueError('Weights may only be fitted on router_fit')
    features, targets = np.asarray(features, float), np.asarray(targets, float)
    if features.ndim != 3 or targets.shape != (len(features) - 1, features.shape[1]):
        raise ValueError('Adjacent targets must align with features')
    if not features.shape[1] or not np.isfinite(features).all() or not np.isfinite(targets).all() or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Nonempty finite fit arrays and positive ridge required')
    weights = []
    for x, y in zip(features[:-1], targets):
        design = np.c_[x, np.ones(len(x))]
        regularizer = np.eye(design.shape[1]) * ridge
        regularizer[-1, -1] = 0  # intercept is not penalized
        weights.append(np.linalg.solve(design.T @ design + regularizer, design.T @ y))
    return np.asarray(weights, dtype=np.float32)


def causal_exits(features, weights, costs, budget, incremental_cost, lam, margin):
    x, w = np.asarray(features), np.asarray(weights)
    costs, inc = np.asarray(costs, float), np.asarray(incremental_cost, float)
    if x.ndim != 3 or w.shape != (len(x) - 1, x.shape[2] + 1) or costs.shape != (len(x),) or inc.shape != (len(x) - 1,):
        raise ValueError('Invalid causal routing dimensions')
    if not np.isfinite(costs).all() or np.any(np.diff(costs) <= 0) or costs[0] <= 0 or not np.isfinite(budget) or budget < costs[0]:
        raise ValueError('Invalid backbone budget/costs')
    if not np.isfinite(w).all() or not np.isfinite(inc).all() or np.any(inc < 0) or not np.isfinite([lam, margin]).all() or lam < 0:
        raise ValueError('Invalid routing coefficients')
    exits = np.zeros(x.shape[1], dtype=np.int64)
    active = np.ones(x.shape[1], dtype=bool)
    for k in range(len(x) - 1):
        if not active.any() or costs[k + 1] > budget:
            break
        current = x[k, active]  # no future row is read for stopped inputs
        if not np.isfinite(current).all():
            raise ValueError('Reached online features must be finite')
        gain = current @ w[k, :-1] + w[k, -1]
        continuing = gain > margin + lam * inc[k]
        indices = np.flatnonzero(active)
        active[indices[~continuing]] = False
        exits[indices[continuing]] = k + 1
    return exits


def hash_mixture(ids, probability, seed):
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Mixture probability must be in [0,1]')
    # Fixed, label-free scheduler; stable under batching and order changes.
    return np.array([int.from_bytes(hashlib.sha256(f'P10:{seed}:{s}'.encode()).digest()[:8], 'big') / 2**64 < probability for s in ids])


def match_gates(points, criterion, target, role):
    if role != 'model_select':
        raise ValueError('Matching weights require model_select')
    if criterion not in ('acceptance', 'risk') or not 0 < target <= 1:
        raise ValueError('Invalid matching criterion')
    candidates = []
    for i, low in enumerate(points):
        for high in points[i:]:
            a, b = low['acceptance'], high['acceptance']
            ea = low['accepted_errors'] / low['n']
            eb = high['accepted_errors'] / high['n']
            if criterion == 'acceptance':
                if not a <= target <= b or b == a:
                    continue
                weight = (target - a) / (b - a)
            else:
                # The risk constraint is linear in accepted-error mass.
                delta = (eb - ea) - target * (b - a)
                feasible = []
                for w in (0., 1., (target * a - ea) / delta if delta else -1.):
                    if 0 <= w <= 1 and ea + w * (eb - ea) <= target * (a + w * (b - a)) + 1e-12:
                        feasible.append(w)
                if not feasible:
                    continue
                weight = max(feasible)
            acceptance = a + weight * (b - a)
            error_mass = ea + weight * (eb - ea)
            candidates.append(dict(low=low['threshold'], high=high['threshold'], weight_high=float(weight),
                                   development_acceptance=float(acceptance), development_risk=float(error_mass / acceptance) if acceptance else None))
    if not candidates:
        return dict(low=None, high=None, weight_high=0., development_acceptance=0., development_risk=None, matched=False)
    best = min(candidates, key=lambda p: (-p['development_acceptance'] if criterion == 'risk' else p['development_risk'], p['weight_high']))
    best['matched'] = best['development_acceptance'] > 0
    return best


def mixture_point(scores, errors, frozen):
    scores, errors = np.asarray(scores), np.asarray(errors, bool)
    if scores.ndim != 1 or errors.shape != scores.shape or not len(scores):
        raise ValueError('Nonempty aligned scores/errors required')
    masks = [np.zeros(len(scores), bool) if t is None else scores <= t for t in (frozen['low'], frozen['high'])]
    probability = (1 - frozen['weight_high']) * masks[0] + frozen['weight_high'] * masks[1]
    accepted = float(probability.sum())
    error_mass = float((probability * errors).mean())
    return dict(acceptance=accepted / len(scores), risk=error_mass * len(scores) / accepted if accepted else None,
                correct_acceptance=float((probability * ~errors).mean()), wrong_acceptance=error_mass)
