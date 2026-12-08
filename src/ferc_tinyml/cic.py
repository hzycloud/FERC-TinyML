"""Publisher-verified CIC confidence intervals and fixed-sequence calibration."""
import math

import numpy as np
from scipy.stats import beta


def _validate_counts(m, n):
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
           for value in (m, n)):
        raise ValueError('Counts must be integers')
    if n < 0 or m < 0 or m > n:
        raise ValueError('Require 0 <= m <= n')


def upper_bound(m, n, delta, method):
    """One-sided upper bound from CIC equations 10/11."""
    _validate_counts(m, n)
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must be in (0,1)')
    if method not in ('cp', 'hoeffding'):
        raise ValueError('Unknown bound method')
    if n == 0:
        return 1.
    if method == 'cp':
        return 1. if m == n else float(beta.ppf(1-delta, m+1, n-m))
    empirical = m/n
    return float(min(1., empirical + math.sqrt(math.log(1/delta)/(2*n))))


def calibrate_cic(scores, errors, thresholds, risk, delta, method='cp'):
    """Calibrate one complete frozen policy and stop at the first failure."""
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if scores.ndim != 1 or errors.ndim != 1 or scores.shape != errors.shape:
        raise ValueError('scores and errors must be one-dimensional with equal length')
    if not np.isfinite(scores).all():
        raise ValueError('scores must be finite')
    if not np.isfinite(errors).all() or not np.isin(errors, (0, 1)).all():
        raise ValueError('errors must be binary')
    if thresholds.ndim != 1 or not len(thresholds) or not np.isfinite(thresholds).all():
        raise ValueError('thresholds must be a finite nonempty sequence')
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError('thresholds must be strictly increasing')
    if not np.isfinite(risk) or not 0 < risk < 1:
        raise ValueError('risk must be in (0,1)')
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError('delta must be in (0,1)')

    steps = []
    calibrated_index = None
    stopped_index = None
    for index, threshold in enumerate(thresholds):
        selected = scores <= threshold
        n = int(selected.sum())
        m = int(errors[selected].sum())
        bound = upper_bound(m, n, delta, method)
        certified = bound <= risk
        steps.append(dict(index=index, threshold=float(threshold), n=n, m=m,
                          empirical_risk=(m/n if n else 1.),
                          upper_bound=bound, certified=bool(certified)))
        if not certified:
            stopped_index = index
            break
        calibrated_index = index

    threshold = None if calibrated_index is None else float(thresholds[calibrated_index])
    acceptance_count = 0 if calibrated_index is None else steps[calibrated_index]['n']
    return dict(method=method, risk=float(risk), delta=float(delta),
                candidate_thresholds=thresholds.tolist(), threshold=threshold,
                null=threshold is None, calibrated_index=calibrated_index,
                stopped_index=stopped_index, steps=steps,
                evaluated_candidates=len(steps),
                acceptance_count=acceptance_count,
                iid_certificate_scope='Requires IID calibration and deployment pairs')


def monte_carlo_cic(error_scale, n, replications, thresholds, risk, delta,
                    method='cp', seed=0):
    """Validate CIC in a synthetic IID model with known population risk.

    Scores are U~Uniform(0,1), with P(E=1|U=u)=error_scale*(1-u). Thus the
    exact conditional risk at threshold t is error_scale*(1-t/2).
    """
    if not np.isfinite(error_scale) or not 0 <= error_scale <= 1:
        raise ValueError('error_scale must be in [0,1]')
    if not isinstance(n, int) or n < 1 or not isinstance(replications, int) or replications < 1:
        raise ValueError('n and replications must be positive integers')
    thresholds = np.asarray(thresholds, dtype=np.float64)
    rng = np.random.default_rng(seed)
    selected = []
    violations = 0
    acceptance = []
    for _ in range(replications):
        scores = rng.random(n)
        probabilities = error_scale * (1-scores)
        errors = (rng.random(n) < probabilities).astype(np.int8)
        result = calibrate_cic(scores, errors, thresholds, risk, delta, method)
        threshold = result['threshold']
        selected.append(threshold)
        if threshold is None:
            acceptance.append(0.)
        else:
            true_risk = error_scale*(1-threshold/2)
            violations += int(true_risk > risk)
            acceptance.append(threshold)
    null_count = sum(threshold is None for threshold in selected)
    nonnull = replications-null_count
    population_risks = [error_scale*(1-t/2) for t in thresholds]
    return dict(scope='IID known-truth simulation only', error_scale=float(error_scale),
                n=n, replications=replications, risk=float(risk), delta=float(delta),
                method=method, seed=int(seed), thresholds=thresholds.tolist(),
                population_risk_by_threshold=population_risks,
                selected_thresholds=selected, null_count=null_count,
                null_frequency=null_count/replications, violation_count=violations,
                violation_frequency_all=violations/replications,
                violation_frequency_nonnull=(violations/nonnull if nonnull else None),
                mean_acceptance_probability=float(np.mean(acceptance)))
