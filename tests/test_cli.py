import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def invoke(*args):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
    return subprocess.run([sys.executable, '-m', 'ferc_tinyml.cli', *map(str, args)],
                          capture_output=True, text=True, env=env)


def test_cli_help_and_missing_data(tmp_path):
    assert invoke('--help').returncode == 0
    assert invoke('train', '--help').returncode == 0
    assert invoke('fit-router', '--help').returncode == 0
    assert invoke('audit-eefp', '--help').returncode == 0
    assert invoke('calibrate', '--help').returncode == 0
    assert invoke('evaluate', '--help').returncode == 0
    assert invoke('study', '--help').returncode == 0
    result = invoke('data', 'inspect', '--prepared', tmp_path)
    assert result.returncode != 0
    assert not list(tmp_path.iterdir())


def test_smoke_uses_no_calibration_or_test_values(tmp_path):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    manifest = {'subject_split': {'train': [1], 'model_select': [2]}, 'dataset': 'fixture'}
    def save(held):
        np.savez_compressed(prepared / 'windows.npz',
                            x=np.array([[[1., 2.]], [[9., 10.]], [[1., 2.]],
                                        [[held, held]], [[held, held]]], dtype=np.float32),
                            y=np.array([0, 1, 0, 1, 1]),
                            role=np.array(['train', 'train', 'model_select', 'cic_cal', 'test']),
                            mean=np.zeros((1, 1, 1)), scale=np.ones((1, 1, 1)))
        manifest['artifact_sha256'] = hashlib.sha256((prepared / 'windows.npz').read_bytes()).hexdigest()
        (prepared / 'manifest.json').write_text(json.dumps(manifest))
    save(10.)
    out1 = tmp_path / 'run1'
    assert invoke('smoke', '--prepared', prepared, '--output', out1).returncode == 0
    save(100000.)
    out2 = tmp_path / 'run2'
    assert invoke('smoke', '--prepared', prepared, '--output', out2).returncode == 0
    a = json.loads((out1 / 'metrics.json').read_text())
    b = json.loads((out2 / 'metrics.json').read_text())
    assert a == b
    assert a['stage'] == 'P1_DATA_SANITY_ONLY'
    assert a['model_select_accuracy'] == 1.
    assert a['final_test_evaluated'] is False


def test_smoke_rejects_changed_artifact_before_writing(tmp_path):
    (tmp_path / 'manifest.json').write_text(json.dumps({'artifact_sha256': '0' * 64}))
    (tmp_path / 'windows.npz').write_bytes(b'changed data')
    out = tmp_path / 'result'
    result = invoke('smoke', '--prepared', tmp_path, '--output', out)
    assert result.returncode != 0
    assert 'SHA256' in result.stderr
    assert not out.exists()
