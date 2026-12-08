"""Q15 packing and device-result contracts for the frozen P15 deployment."""
import struct

import numpy as np

from .p15_routing import quantize_weights


Q15_ONE = 1 << 15
PARAMETER_BYTES = 104
RESULT_BYTES = 24
FAMILY_ORDER = (
    'P15-Control',
    'P15-A',
    'P15-B',
    'P15-C',
    'P15-Final',
)
_RESULT = struct.Struct('<4BiII6B2x')


def _int32(value, name):
    value = int(value)
    if not -(1 << 31) <= value < (1 << 31):
        raise ValueError(f'{name} exceeds int32')
    return value


def parameter_bytes(spec, threshold=None):
    """Pack one policy exactly as ``p15_parameters`` is laid out in C."""
    if spec.get('family') not in FAMILY_ORDER:
        raise ValueError('Unknown P15 family')
    weights = quantize_weights(np.asarray(spec['weights'], dtype=np.float64))
    costs = np.asarray(spec['incremental_cost'], dtype=np.float64)
    if costs.shape != (2,) or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError('Two finite nonnegative continuation costs required')
    lam, margin = float(spec['lam']), float(spec['margin'])
    if not np.isfinite([lam, margin]).all() or lam < 0 or margin < 0:
        raise ValueError('Invalid P15 penalty or margin')
    penalty_unrounded = lam * costs * Q15_ONE
    if not np.isfinite(penalty_unrounded).all():
        raise ValueError('penalty exceeds finite representation')
    penalty_float = np.rint(penalty_unrounded)
    if np.any(np.abs(penalty_float) > np.iinfo(np.int64).max):
        raise ValueError('penalty exceeds int64')
    penalty = penalty_float.astype(np.int64)
    margin_q15 = int(np.rint(margin * Q15_ONE))
    null_threshold = int(threshold is None)
    threshold_q15 = 0 if threshold is None else int(threshold)
    conservative = int(bool(spec['conservative']))
    if conservative not in (0, 1):
        raise ValueError('conservative must be boolean')
    values = (
        *(_int32(value, 'weight') for value in weights.reshape(-1)),
        *(_int32(value, 'penalty') for value in penalty),
        _int32(margin_q15, 'margin'),
        conservative,
        _int32(threshold_q15, 'threshold'),
        null_threshold,
    )
    packed = struct.pack('<20i2iiIiI', *values)
    if len(packed) != PARAMETER_BYTES:
        raise AssertionError('P15 parameter ABI changed')
    return packed


def pack_parameters(specs, thresholds=None):
    """Pack the registered five policy slots in their fixed execution order."""
    thresholds = {} if thresholds is None else thresholds
    if set(specs) != set(FAMILY_ORDER):
        raise ValueError('Exactly the five registered P15 families are required')
    payload = b''.join(
        parameter_bytes(specs[family], thresholds.get(family))
        for family in FAMILY_ORDER
    )
    if len(payload) != PARAMETER_BYTES * len(FAMILY_ORDER):
        raise AssertionError('P15 parameter-block ABI changed')
    return payload


def decode_results(raw, count, slots=10):
    """Decode the C result array without treating its padding bytes as data."""
    raw = bytes(raw)
    expected = int(count) * int(slots) * RESULT_BYTES
    if count < 0 or slots < 1 or len(raw) != expected:
        raise ValueError(f'Expected exactly {expected} P15 result bytes')
    decoded = []
    for index in range(int(count) * int(slots)):
        fields = _RESULT.unpack_from(raw, index * RESULT_BYTES)
        decoded.append(dict(
            exit_index=fields[0],
            prediction=fields[1],
            accepted=fields[2],
            score_calls=fields[3],
            terminal_score_q15=fields[4],
            backbone_macs=fields[5],
            cycles=fields[6],
            evidence=np.asarray(fields[7:13], dtype=np.uint8),
        ))
    return np.asarray(decoded, dtype=object).reshape(int(count), int(slots))


def decision_parity(device, host):
    """Compare measured device decisions with the independent Host-C output."""
    device, host = np.asarray(device, dtype=object), np.asarray(host, dtype=object)
    if device.shape != host.shape or device.ndim != 2 or not device.size:
        raise ValueError('Aligned nonempty device/host result matrices required')
    fields = (
        'exit_index',
        'prediction',
        'accepted',
        'score_calls',
        'terminal_score_q15',
        'backbone_macs',
    )
    agreements = {
        field: float(np.mean([
            int(device[i, j][field]) == int(host[i, j][field])
            for i in range(device.shape[0])
            for j in range(device.shape[1])
        ]))
        for field in fields
    }
    evidence = float(np.mean([
        np.array_equal(device[i, j]['evidence'], host[i, j]['evidence'])
        for i in range(device.shape[0])
        for j in range(device.shape[1])
    ]))
    passed = all(value == 1. for value in agreements.values()) and evidence == 1.
    return dict(
        status='PASS' if passed else 'FAIL',
        agreements=agreements,
        evidence_agreement=evidence,
    )


def selected_metrics(results, labels):
    """Compute deployment metrics from the selected-exit result fields."""
    labels = np.asarray(labels, dtype=np.int64)
    exits = np.asarray([row['exit_index'] for row in results], dtype=np.int64)
    predictions = np.asarray(
        [row['prediction'] for row in results], dtype=np.int64)
    accepted = np.asarray(
        [row['accepted'] for row in results], dtype=bool)
    scores = np.asarray(
        [row['terminal_score_q15'] for row in results], dtype=np.int64)
    cycles = np.asarray([row['cycles'] for row in results], dtype=np.int64)
    if not (
        labels.ndim == 1
        and predictions.shape == labels.shape
        and accepted.shape == labels.shape
        and scores.shape == labels.shape
        and cycles.shape == labels.shape
    ):
        raise ValueError('Aligned nonempty deployment results required')
    errors = predictions != labels
    count = int(accepted.sum())
    return dict(
        n=len(labels),
        accepted=count,
        accepted_errors=int((accepted & errors).sum()),
        acceptance=float(accepted.mean()),
        risk=float(errors[accepted].mean()) if count else None,
        correct_acceptance=float((accepted & ~errors).mean()),
        accuracy=float((~errors).mean()),
        exit_counts=np.bincount(exits, minlength=3).tolist(),
        mean_cycles=float(cycles.mean()),
        p95_cycles=float(np.quantile(cycles, .95)),
    )
