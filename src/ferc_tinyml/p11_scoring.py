"""P11 compatible scoring and read-only factorial/CIC diagnostics."""
import numpy as np
import torch

from .cic import calibrate_cic, upper_bound


def fit_score(features, errors, sample_weight, l2, seed, epochs, learning_rate, role):
    if role != 'score_fit':
        raise ValueError('Only declared score_fit observations may train a scorer')
    x, y, weight = [torch.as_tensor(a, dtype=torch.float32).detach().clone() for a in (features, errors, sample_weight)]
    if x.ndim != 3 or y.shape != x.shape[:2] or weight.shape != y.shape or x.shape[1] < 1 or x.shape[0] < 2:
        raise ValueError('Aligned nonempty exits x samples x features required')
    if not all(torch.isfinite(a).all() for a in (x, y, weight)) or not torch.isin(y, torch.tensor([0., 1.])).all() or torch.any(weight < 0) or weight.sum() <= 0:
        raise ValueError('Finite arrays, binary errors and nonnegative nonzero weights required')
    if not np.isfinite([l2, learning_rate]).all() or l2 < 0 or learning_rate <= 0 or not isinstance(epochs, int) or epochs < 1:
        raise ValueError('Invalid score fitting configuration')
    torch.manual_seed(seed)
    # Zero initialization is deterministic; the five backbone seeds still vary.
    coefficients = torch.nn.Parameter(torch.zeros((x.shape[0], x.shape[2] + 1)))
    optimizer = torch.optim.Adam([coefficients], lr=learning_rate)
    history = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = torch.einsum('knf,kf->kn', x, coefficients[:, :-1]) + coefficients[:, -1, None]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
        loss = (bce * weight).sum() / weight.sum() + l2 * coefficients[:, :-1].square().mean()
        if not torch.isfinite(loss): raise ValueError('Nonfinite score loss')
        loss.backward(); optimizer.step(); history.append(float(loss.detach()))
    return dict(weights=coefficients.detach().numpy().tolist(), l2=float(l2), seed=seed,
                parameter_count=coefficients.numel(), terminal_macs=x.shape[2], loss_history=history,
                input_features='same current/past nine online features', online_future_information=False)


def terminal_scores(weights, features, exits):
    w, x, exits = np.asarray(weights, np.float32), np.asarray(features), np.asarray(exits)
    if x.ndim != 3 or w.shape != (x.shape[0], x.shape[2] + 1) or exits.shape != (x.shape[1],) or not np.issubdtype(exits.dtype, np.integer):
        raise ValueError('Invalid scorer shapes/exit indices')
    if np.any(exits < 0) or np.any(exits >= len(x)) or not np.isfinite(w).all():
        raise ValueError('Invalid scorer coefficients/exit indices')
    selected = x[exits, np.arange(len(exits))].astype(np.float32)
    if not np.isfinite(selected).all(): raise ValueError('Reached terminal features must be finite')
    logits = np.einsum('nf,nf->n', selected, w[exits, :-1]) + w[exits, -1]
    return (1 / (1 + np.exp(-np.clip(logits, -80, 80)))).astype(np.float64)


def total_cost_metrics(backbone_macs, route_macs, terminal_macs, accepted, correct):
    backbone, gate, accepted, correct = map(np.asarray, (backbone_macs, route_macs, accepted, correct))
    if backbone.ndim != 1 or not len(backbone) or any(a.shape != backbone.shape for a in (gate, accepted, correct)):
        raise ValueError('Aligned nonempty per-input cost/decision arrays required')
    if not np.isfinite(backbone).all() or not np.isfinite(gate).all() or np.any(backbone <= 0) or np.any(gate < 0) or not np.isfinite(terminal_macs) or terminal_macs < 0:
        raise ValueError('Invalid arithmetic costs')
    all_cost = backbone + gate + terminal_macs
    successes = int((accepted.astype(bool) & correct.astype(bool)).sum())
    return dict(total_macs=float(all_cost.sum()), mean_accounted_macs=float(all_cost.mean()),
                p95_accounted_macs=float(np.percentile(all_cost, 95)),
                correct_acceptance=successes / len(all_cost), correct_acceptance_efficiency=successes / float(all_cost.sum()))


def factorial_contrasts(values):
    def difference(a, b):
        return None if values[a] is None or values[b] is None else values[a] - values[b]
    result = dict(score_old_route=difference('F2', 'F1'), route_old_score=difference('F3', 'F1'),
                  score_new_route=difference('F4', 'F3'), route_new_score=difference('F4', 'F2'))
    result['interaction'] = None if any(values[k] is None for k in ('F1', 'F2', 'F3', 'F4')) else values['F4'] - values['F3'] - values['F2'] + values['F1']
    return result


def cic_audit(scores, errors, thresholds, risk=.1, delta=.05):
    certificate = calibrate_cic(scores, errors, thresholds, risk, delta)
    scores, errors = np.asarray(scores), np.asarray(errors)
    candidates = []
    for index, threshold in enumerate(thresholds):
        mask = scores <= threshold; n = int(mask.sum()); m = int(errors[mask].sum())
        bound = upper_bound(m, n, delta, 'cp')
        candidates.append(dict(index=index, threshold=float(threshold), n=n, m=m, empirical_risk=m / n if n else None,
                               upper_bound=bound, individually_passes=bound <= risk,
                               sequence_evaluated=index < certificate['evaluated_candidates'],
                               diagnostic_only=index >= certificate['evaluated_candidates']))
    return dict(certificate=certificate, candidates=candidates)


def select_family(rows, role):
    if role != 'model_select': raise ValueError('Candidate selection requires model_select only')
    if not rows: return None
    return min(rows, key=lambda r: (-r['feasible'], -r['nonnull'], -r['correct_acceptance'], -r['efficiency'], r['p95_macs'], r['variant']))['variant']


def budget_feasibility(target, minimum, maximum):
    if not np.isfinite([target, minimum, maximum]).all() or minimum <= 0 or maximum < minimum:
        raise ValueError('Invalid development cost interval')
    return dict(target=float(target), minimum=float(minimum), maximum=float(maximum),
                feasible=bool(minimum - 1e-8 <= target <= maximum + 1e-8))
