"""Pure four-way policy decision and metric helpers."""
import numpy as np


def apply_terminal_decision(uncertainty, terminal_mode, threshold):
    uncertainty = np.asarray(uncertainty, dtype=np.float64)
    if uncertainty.ndim != 1 or not np.isfinite(uncertainty).all():
        raise ValueError('uncertainty must be finite and one-dimensional')
    if terminal_mode not in ('mass_heuristic', 'cic'):
        raise ValueError('Unknown terminal mode')
    if terminal_mode == 'cic' and threshold is None:
        return np.zeros(len(uncertainty), dtype=bool)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('terminal threshold must be in [0,1]')
    return uncertainty <= float(threshold)


def summarize_predictions(labels, predictions, errors, accepted, exits,
                          costs, gate_costs, null):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    errors = np.asarray(errors)
    accepted = np.asarray(accepted)
    exits = np.asarray(exits)
    costs = np.asarray(costs, dtype=np.float64)
    gate_costs = np.asarray(gate_costs, dtype=np.float64)
    n = len(labels)
    if n == 0 or any(len(values) != n for values in
                     (predictions, errors, accepted, exits, gate_costs)):
        raise ValueError('All sample arrays must have the same nonzero length')
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError('labels and predictions must be integer arrays')
    if not np.issubdtype(exits.dtype, np.integer):
        raise ValueError('exits must be integers')
    if not np.isin(errors, (0, 1)).all():
        raise ValueError('errors must be binary')
    if not np.isin(accepted, (0, 1)).all():
        raise ValueError('accepted must be binary')
    if not np.array_equal(errors.astype(np.int8),
                          (predictions != labels).astype(np.int8)):
        raise ValueError('error labels disagree with predictions')
    if costs.ndim != 1 or not len(costs) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError('costs must be a finite nonnegative per-exit profile')
    if np.any(exits < 0) or np.any(exits >= len(costs)):
        raise ValueError('Exit index outside cost profile')
    if not np.isfinite(gate_costs).all() or np.any(gate_costs < 0):
        raise ValueError('gate_costs must be finite and nonnegative')
    accepted = accepted.astype(bool)
    if null and accepted.any():
        raise ValueError('NULL policy cannot accept predictions')
    accepted_errors = errors.astype(bool)[accepted]
    backbone = costs[exits]
    total = backbone+gate_costs
    return dict(
        sample_count=int(n),
        overall_accuracy=float(1-errors.astype(float).mean()),
        acceptance_rate=float(accepted.mean()),
        accepted_count=int(accepted.sum()),
        selective_risk=(float(accepted_errors.mean()) if accepted.any() else None),
        exit_counts=np.bincount(exits,minlength=len(costs)).tolist(),
        mean_backbone_macs=float(backbone.mean()),
        mean_gate_macs=float(gate_costs.mean()),
        mean_total_macs=float(total.mean()),
        null=bool(null))
