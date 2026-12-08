import importlib.util
from pathlib import Path

import pytest

from ferc_tinyml.stm32_protocol import (
    BENCHMARK_MODES,
    INPUT_BYTES,
    build_benchmark_request,
)


ROOT = Path(__file__).resolve().parents[1]


def helper():
    spec = importlib.util.spec_from_file_location(
        'selected_replay_benchmark',
        ROOT / 'scripts/benchmark_selected_replay.py',
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_rows(window_count=2):
    rows = {}
    for row in range(window_count):
        for mode, name in enumerate(BENCHMARK_MODES):
            rows[(row, mode)] = {
                'row': row,
                'mode': mode,
                'exit_index': row % 3,
                'prediction': row % 6,
                'accepted': int(mode in (0, 1)),
                'score_calls': 1,
                'terminal_score_q15': -1000 if mode >= 2 else 0,
                'backbone_macs': 23088,
            }
    return rows


def request_stream(window_count=2):
    zero = bytes(INPUT_BYTES)
    parts = [
        build_benchmark_request(zero, mode)
        for mode in BENCHMARK_MODES
        for _ in range(20)
    ]
    for row in range(window_count):
        inputs = bytes([row]) + bytes(INPUT_BYTES - 1)
        for offset in range(5):
            mode = BENCHMARK_MODES[(row + offset) % 5]
            parts.append(build_benchmark_request(inputs, mode))
    return b''.join(parts)


def test_plan_removes_100_warmups_and_preserves_rotated_order():
    module = helper()
    plan = module.build_measurement_plan(request_stream(), expected_rows())
    assert len(plan) == 10
    assert [(item['row'], item['mode']) for item in plan] == [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 0),
    ]
    assert all(len(item['request']) == module.REQUEST_BYTES for item in plan)


def test_plan_rejects_truncation_and_mode_rotation_drift():
    module = helper()
    with pytest.raises(ValueError, match='length'):
        module.build_measurement_plan(request_stream()[:-1], expected_rows())
    data = bytearray(request_stream())
    measured_at = module.WARMUP_REQUESTS * module.REQUEST_BYTES
    data[measured_at + 11] = 4
    with pytest.raises(ValueError, match='rotation'):
        module.build_measurement_plan(bytes(data), expected_rows())


@pytest.mark.parametrize(
    'field,value',
    [
        ('mode', 'P'),
        ('exit_index', 2),
        ('prediction', 5),
        ('accepted', 0),
        ('score_calls', 2),
        ('terminal_score_q15', 7),
        ('backbone_macs', 1),
    ],
)
def test_every_decision_field_must_match_frozen_host_result(field, value):
    module = helper()
    expected = expected_rows()[(0, 0)]
    actual = {
        'mode': 'B0',
        'exit_index': 0,
        'prediction': 0,
        'accepted': 1,
        'score_calls': 1,
        'terminal_score_q15': 0,
        'backbone_macs': 23088,
    }
    actual[field] = value
    assert module.decision_mismatches(actual, expected) == [field]


def test_summary_counts_rejections_and_retains_all_modes():
    module = helper()
    actual = [
        dict(mode='B0', cycles=100, exit_index=0, prediction=1, label=1,
             accepted=1,
             stack_high_water_bytes=700, clock_hz=72000000),
        dict(mode='B0', cycles=300, exit_index=2, prediction=2, label=1,
             accepted=0,
             stack_high_water_bytes=720, clock_hz=72000000),
        dict(mode='P', cycles=200, exit_index=1, prediction=4, label=3,
             accepted=1,
             stack_high_water_bytes=710, clock_hz=72000000),
    ]
    summary = module.summarize_device_rows(actual)
    assert summary['B0']['sample_count'] == 2
    assert summary['B0']['accepted_count'] == 1
    assert summary['B0']['acceptance_rate'] == pytest.approx(0.5)
    assert summary['B0']['exit_counts'] == [1, 0, 1]
    assert summary['B0']['coverage'] == pytest.approx(0.5)
    assert summary['B0']['selective_risk'] == pytest.approx(0.0)
    assert summary['B0']['cycles']['mean'] == pytest.approx(200)
    assert summary['B0']['stack_high_water_bytes']['max'] == 720
    assert summary['P']['sample_count'] == 1
    assert summary['P']['coverage'] == pytest.approx(1.0)
    assert summary['P']['selective_risk'] == pytest.approx(1.0)


def test_raw_writer_ignores_extra_parsed_response_fields(tmp_path):
    module = helper()
    output = tmp_path / 'responses.csv'
    module.write_rows(output, [{
        'request_index': 0,
        'row': 0,
        'id': 'window-0',
        'subject': 10,
        'label': 1,
        'mode': 'B0',
        'status': 0,
        'exit_index': 0,
        'prediction': 1,
        'accepted': 1,
        'score_calls': 1,
        'terminal_score_q15': 0,
        'backbone_macs': 23088,
        'cycles': 100,
        'clock_hz': 72000000,
        'stack_high_water_bytes': 700,
        'evidence': [1, 2, 3, 4, 5, 6],
    }])
    assert 'evidence' not in output.read_text(encoding='utf-8').splitlines()[0]
