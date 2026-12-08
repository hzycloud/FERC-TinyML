import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.m1b_experiment import run_m1b_smoke
from ferc_tinyml.m1b_verification import verify_m1b_run


def m1b_fixture_data(path):
    path.mkdir(exist_ok=True)
    generator = np.random.default_rng(13)
    x = generator.normal(size=(30, 9, 128)).astype('float32')
    roles = np.array(
        ['train'] * 10
        + ['model_select'] * 8
        + ['router_fit'] * 6
        + ['cic_cal'] * 4
        + ['test'] * 2
    )
    subjects = np.array(
        [1] * 10 + [2] * 4 + [3] * 4 + [4] * 6 + [5] * 2 + [7] * 2 + [6] * 2)
    np.savez_compressed(
        path / 'windows.npz',
        x=x,
        y=np.arange(30) % 6,
        subject=subjects,
        role=roles,
        ids=np.arange(30).astype(str),
        mean=np.zeros((1, 9, 1)),
        scale=np.ones((1, 9, 1)),
    )
    manifest = {
        'artifact_sha256': hashlib.sha256(
            (path / 'windows.npz').read_bytes()).hexdigest(),
        'dataset': 'm1b_fixture',
        'subject_split': {
            'train': [1],
            'model_select': [2, 3],
            'router_fit': [4],
            'cic_cal': [5, 7],
            'test': [6],
        },
    }
    (path / 'manifest.json').write_text(json.dumps(manifest))


def test_m1b_real_fixture_run_and_verifier(tmp_path):
    prepared = tmp_path / 'data'
    m1b_fixture_data(prepared)
    base_config = {
        'prepared': str(prepared),
        'results': str(tmp_path),
        'channels': [8, 16, 24],
        'classes': 6,
        'window': 128,
        'float_epochs': 1,
        'qat_epochs': 1,
        'batch_size': 4,
        'learning_rate': .003,
        'qat_learning_rate': .0005,
        'threads': 1,
        'backend': 'onednn',
        'confidence_threshold': .8,
        'mass_threshold': .4,
        'budget_exit': 1,
    }
    train_experiment(base_config, seed=42, run_id='base')
    config = {
        'alpha': .1,
        'epochs': 2,
        'learning_rate': .03,
        'correction_scale': .25,
        'thresholds': [.1, .5, .9, 1.0],
        'per_sample_budget_exit': 2,
        'mean_cost_exit': 1,
        'batch_size': 4,
        'threads': 1,
        'seed': 42,
    }
    output = tmp_path / 'm1b'
    metrics = run_m1b_smoke(
        tmp_path / 'base', prepared, output, config, run_id='m1b')
    assert metrics['development_only'] is True
    assert metrics['final_test_evaluated'] is False
    assert metrics['test_data_used'] is False
    assert metrics['subjects']['threshold_tune'] == [2]
    assert metrics['subjects']['evaluation'] == [3]
    assert np.isfinite(
        metrics['evaluation']['effect_corrected_minus_base']['overall_accuracy'])
    result = verify_m1b_run(output)
    assert result['status'] == 'PASS_M1B_DEVELOPMENT_EEFP_CP'
    assert result['final_protocol_eligible'] is False
    assert (output / 'corrector.pt').is_file()


def test_m1b_config_rejects_test_selection_style_thresholds(tmp_path):
    config = {
        'alpha': .1,
        'epochs': 1,
        'learning_rate': .01,
        'correction_scale': .25,
        'thresholds': [.5, .5],
        'per_sample_budget_exit': 2,
        'mean_cost_exit': 1,
        'batch_size': 1,
        'threads': 1,
        'seed': 1,
    }
    with pytest.raises(ValueError, match='thresholds'):
        run_m1b_smoke(
            tmp_path / 'missing-run',
            tmp_path / 'missing-data',
            tmp_path / 'output',
            config,
        )
