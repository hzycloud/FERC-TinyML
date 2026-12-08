"""Offline synthetic ABI fixtures; no experiment or device measurement is run."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_p15


def _fixture(tmp_path, monkeypatch):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    output = tmp_path / 'results/p15'
    deploy = output / 'deployment'
    deploy.mkdir(parents=True)
    inputs = bytes([17]) * 1152 + bytes([23]) * 1152
    parameters = bytes(520)
    (deploy / 'test-inputs.u8').write_bytes(inputs)
    (deploy / 'parameters.bin').write_bytes(parameters)
    np.savez(deploy / 'test-meta.npz', labels=[1, 1], ids=['a', 'b'], subject=[10, 10])
    result = struct.pack('<4BiII6B2x', 0, 1, 1, 0, 0, 23088, 0, *([0] * 6))
    (deploy / 'test-final-results.bin').write_bytes(result * 20)
    save(output / 'build.json', dict(flash_bytes=100, static_sram_bytes=200))
    freeze = dict(
        test_count=2, build_report_sha256=digest(output / 'build.json'),
        artifacts={name: digest(deploy / name) for name in
                   ['test-inputs.u8', 'parameters.bin', 'test-meta.npz']},
        commands=dict(test_final=dict(output_sha256=digest(deploy / 'test-final-results.bin'))),
    )
    save(deploy / 'freeze.json', freeze)
    save(deploy / 'seal.json', dict(freeze_sha256=digest(deploy / 'freeze.json')))
    captures = []
    for index, stack in enumerate([700, 400]):
        data = bytearray(13832)
        header = [0x50313542, 1, 2, 0, 1, 0, 72000000, stack] + [0] * 8
        struct.pack_into('<16I', data, 0, *header)
        data[64:584] = parameters
        item = inputs[index * 1152:(index + 1) * 1152]
        data[584:584 + 1152] = item
        measured = struct.pack('<4BiII6B2x', 0, 1, 1, 0, 0, 23088,
                               (index + 1) * 100, *([0] * 6))
        data[11912:11912 + 240] = measured * 10
        path = output / f'capture-{index}.bin'
        path.write_bytes(data)
        captures.append(dict(index=index, count=1, stack=stack, capture=str(path),
                             capture_sha256=digest(path), input_sha256=hashlib.sha256(item).hexdigest()))
    report = dict(status='PASS_REAL_MCU_REPLAY', flash_restored_byte_exact=True,
                  hardware='OFFLINE_SYNTHETIC_TEST_ONLY', captures=captures,
                  build_report_sha256=digest(output / 'build.json'))
    save(output / 'replay/latest.json', report)
    monkeypatch.setattr(run_p15, 'OUT', output)
    monkeypatch.setattr(run_p15, 'ROOT', tmp_path)
    return output, report


def test_successful_analysis_uses_max_stack_across_resume_segments(tmp_path, monkeypatch):
    output, _ = _fixture(tmp_path, monkeypatch)
    run_p15.analyze_replay()
    result = json.loads((output / 'replay_metrics.json').read_text())
    assert result['device'] == 'OFFLINE_SYNTHETIC_TEST_ONLY'
    assert result['parity']['status'] == 'PASS'
    assert len(result['methods']) == 10
    assert all(row['stack_bytes'] == 700 for row in result['methods'])
    assert all(row['mean_cycles'] == 150 for row in result['methods'])
    assert all(row['energy_proxy'] is None for row in result['methods'])


def test_cycle_byte_corruption_is_rejected_before_metrics(tmp_path, monkeypatch):
    output, report = _fixture(tmp_path, monkeypatch)
    path = Path(report['captures'][0]['capture'])
    data = bytearray(path.read_bytes())
    data[11912 + 12] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match='capture changed'):
        run_p15.analyze_replay()
    assert not (output / 'replay_metrics.json').exists()


def test_stack_metadata_must_match_authenticated_mailbox(tmp_path, monkeypatch):
    output, report = _fixture(tmp_path, monkeypatch)
    report['captures'][0]['stack'] = 2048
    (output / 'replay/latest.json').write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError, match='stack'):
        run_p15.analyze_replay()
    assert not (output / 'replay_metrics.json').exists()
