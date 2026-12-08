"""P15 finite, causal routing. The registered last optimization round."""
import numpy as np


def acceptance_utility(correct, scores, thresholds):
    correct, scores = np.asarray(correct), np.asarray(scores, float)
    t = np.asarray(thresholds, float)
    if correct.shape != scores.shape or scores.ndim != 2 or not len(t):
        raise ValueError('Aligned exit/sample scores and nonempty thresholds required')
    if not np.isfinite(scores).all() or not np.isfinite(t).all() or not np.isin(correct, [0, 1]).all():
        raise ValueError('Finite scores and binary correctness required')
    correct=correct.astype(np.float64)
    accept_weight = np.mean(scores[..., None] <= t, axis=-1)
    return accept_weight * (correct - 9 * (1 - correct)) / 9


def continuation_destinations(base_scores, threshold):
    b = np.asarray(base_scores, float)
    if b.ndim != 2 or len(b) != 3 or not np.isfinite(b).all():
        raise ValueError('Three finite baseline exit rows required')
    destination = np.full((2, b.shape[1]), 2, dtype=int)
    destination[0, b[1] <= threshold] = 1
    return destination


def targets(predictions, labels, scores, thresholds, base_scores, base_threshold):
    p,y=np.asarray(predictions),np.asarray(labels)
    if p.ndim!=2 or y.shape!=(p.shape[1],):
        raise ValueError('Aligned exit predictions and router_fit labels required')
    correct=(p==y[None,:]).astype(float)
    utility=acceptance_utility(correct,scores,thresholds)
    destination=continuation_destinations(base_scores,base_threshold)
    rows=np.arange(len(y))
    acc=np.array([correct[destination[k],rows]-correct[k] for k in range(2)])
    ca=np.array([utility[destination[k],rows]-utility[k] for k in range(2)])
    return acc,ca,destination


def candidate_specs(config):
    import itertools
    result=[]
    for family in ['P15-Control','P15-A','P15-B','P15-C','P15-Final']:
        margins=config['conservative_margin'] if family=='P15-Final' else [0.]
        for ridge,lam,margin in itertools.product(config['ridge'],config['lambda'],margins):
            result.append(dict(id=f'{family}_r{ridge:g}_l{lam:g}_m{margin:g}',family=family,ridge=ridge,lam=lam,margin=margin,
                target='ACC' if family in ('P15-Control','P15-A') else 'CA',
                cost_kind='MAC' if family in ('P15-Control','P15-B') else 'MCU',conservative=family=='P15-Final'))
    return result


def route(features, base_scores, weights, cost, lam, base_threshold, *, conservative=False, margin=0):
    x, b, w = np.asarray(features, float), np.asarray(base_scores, float), np.asarray(weights, float)
    cost = np.asarray(cost, float)
    if x.ndim != 3 or x.shape[0] != 3 or x.shape[2] != 9 or b.shape != x.shape[:2] or w.shape != (2, 10):
        raise ValueError('Expected three exits, nine features and two ten-coefficient heads')
    if cost.shape != (2,) or not np.isfinite(cost).all() or np.any(cost < 0) or not np.isfinite(w).all():
        raise ValueError('Finite nonnegative costs and finite weights required')
    if not np.isfinite([lam, margin, base_threshold]).all() or lam < 0 or margin < 0:
        raise ValueError('Invalid routing scalar')
    exits = np.zeros(x.shape[1], dtype=int)
    calls = np.zeros(x.shape[1], dtype=int)
    active = np.ones(x.shape[1], dtype=bool)
    for k in range(2):
        indices = np.flatnonzero(active)
        if not len(indices):
            break
        if not np.isfinite(b[k, indices]).all():
            raise ValueError('Reached base score must be finite')
        if conservative:
            stopped = indices[b[k, indices] <= base_threshold]
            active[stopped] = False
            indices = indices[b[k, indices] > base_threshold]
        if not len(indices):
            continue
        if not np.isfinite(x[k, indices]).all():
            raise ValueError('Reached features must be finite')
        calls[indices] += 1
        net = x[k, indices] @ w[k, :9] + w[k, 9] - lam * cost[k]
        continuing = net >= -margin if conservative else net > 0
        active[indices[~continuing]] = False
        exits[indices[continuing]] = k + 1
    return exits, calls


def quantize_weights(weights):
    w = np.asarray(weights, float)
    if w.shape != (2, 10) or not np.isfinite(w).all():
        raise ValueError('Two finite ten-coefficient heads required')
    rounded = np.rint(w * 32768)
    if np.any(np.abs(rounded) > np.iinfo(np.int32).max):
        raise ValueError('Q15 coefficient exceeds int32')
    # With each feature in [0,32768], this conservative envelope bounds output.
    if np.any(np.abs(rounded).sum(axis=1) > np.iinfo(np.int32).max):
        raise ValueError('Q15 output envelope exceeds int32')
    return rounded.astype(np.int32)
