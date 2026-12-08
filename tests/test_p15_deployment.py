"""P15 deployment ABI and fail-closed decision checks."""
import struct

import numpy as np
import pytest

from ferc_tinyml.p15_deployment import (
    FAMILY_ORDER,
    PARAMETER_BYTES,
    decode_results,
    decision_parity,
    pack_parameters,
    parameter_bytes,
    selected_metrics,
)


def _spec(family, *, conservative=False, margin=0.):
    weights = np.arange(20, dtype=float).reshape(2, 10) / 32768
    return dict(
        family=family,
        weights=weights,
        incremental_cost=[.25, .5],
        lam=.05,
        margin=margin,
        conservative=conservative,
    )


def test_parameter_block_matches_c_struct_order_and_size():
    specs = {family: _spec(family) for family in FAMILY_ORDER}
    payload = pack_parameters(
        specs, {'P15-Control': 123, 'P15-Final': None})
    assert len(payload) == PARAMETER_BYTES * 5
    first = parameter_bytes(specs['P15-Control'], 123)
    assert len(first) == PARAMETER_BYTES
    weights = struct.unpack_from('<20i', first)
    penalty = struct.unpack_from('<2i', first, 80)
    margin, conservative, threshold, null = struct.unpack_from(
        '<iIiI', first, 88)
    assert weights == tuple(range(20))
    assert penalty == (410, 819)
    assert (margin, conservative, threshold, null) == (0, 0, 123, 0)


def test_parameter_pack_rejects_family_order_and_int32_overflow():
    specs = {family: _spec(family) for family in FAMILY_ORDER}
    with pytest.raises(ValueError):
        pack_parameters({'P15-A': specs['P15-A']})
    specs['P15-A']['lam'] = 1e20
    with pytest.raises(ValueError):
        parameter_bytes(specs['P15-A'])


def test_result_decoder_uses_only_the_c_abi_fields():
    raw = (
        struct.pack('<4BiII6B2x', 2, 5, 1, 2, -17, 74528, 900, 1, 2, 3, 4, 5, 6)
    )
    decoded = decode_results(raw, 1, slots=1)
    assert decoded[0, 0]['exit_index'] == 2
    assert decoded[0, 0]['terminal_score_q15'] == -17
    assert decoded[0, 0]['cycles'] == 900
    assert decoded[0, 0]['evidence'].tolist() == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        decode_results(raw + b'x', 1)


def test_parity_and_metrics_reject_hidden_disagreement():
    rows = decode_results(
        b''.join(
            struct.pack('<4BiII6B2x', 0, 1, 1, 0, 0, 1, 10, *([0] * 6))
            for _ in range(2)
        ),
        2,
        slots=1,
    )
    assert decision_parity(rows, rows)['status'] == 'PASS'
    changed = np.asarray(
        [dict(row) for row in rows.reshape(-1)], dtype=object
    ).reshape(rows.shape)
    changed[1, 0]['accepted'] = 0
    assert decision_parity(changed, rows)['status'] == 'FAIL'
    metrics = selected_metrics(rows[:, 0], [2, 2])
    assert metrics['accepted_errors'] == 2
    assert metrics['risk'] == 1.
