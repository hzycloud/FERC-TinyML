import hashlib
import json

import numpy as np
import pytest

from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.m2_experiment import (
    run_m2_protocol,
    select_paired_corrected_candidate,
)
from ferc_tinyml.m2_verification import verify_m2_run


def m2_fixture_data(path, classes=6):
    path.mkdir(exist_ok=True)
    generator = np.random.default_rng(23)
    x = generator.normal(size=(30, 9, 128)).astype('float32')
    roles = np.array(
        ['train'] * 10
        + ['router_fit'] * 3
        + ['model_select'] * 3
        + ['cic_cal'] * 4
        + ['test'] * 10
    )
    subjects = np.array(
        [1] * 10 + [2] * 3 + [3] * 3 + [4] * 4
        + [5] * 4 + [6] * 3 + [7] * 3)
    np.savez_compressed(
        path / 'windows.npz',
        x=x,
        y=np.arange(30) % classes,
        subject=subjects,
        role=roles,
        ids=np.arange(30).astype(str),
        mean=np.zeros((1, 9, 1)),
        scale=np.ones((1, 9, 1)),
    )
    manifest = {
        'artifact_sha256': hashlib.sha256(
            (path / 'windows.npz').read_bytes()).hexdigest(),
        'dataset': 'm2_fixture',
        'config': {'classes': classes},
        'subject_split': {
            'train': [1],
            'router_fit': [2],
            'model_select': [3],
            'cic_cal': [4],
            'test': [5, 6, 7],
        },
    }
    (path / 'manifest.json').write_text(json.dumps(manifest))


@pytest.mark.parametrize('classes', [5, 6, 7])
def test_m2_final_roles_freeze_and_one_seed_verifier(tmp_path, classes):
    prepared = tmp_path / 'data'
    m2_fixture_data(prepared, classes)
    base_config = {
        'prepared': str(prepared),
        'results': str(tmp_path),
        'channels': [8, 16, 24],
        'classes': classes,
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
        'roles': {
            'train': [1],
            'router_fit': [2],
            'pilot': [3],
            'model_select': [4],
            'cp_cal': [5],
            'cic_cal': [6],
            'test': [7],
        },
        'alpha': .1,
        'epochs': 2,
        'learning_rate': .03,
        'correction_scale': .25,
        'route_thresholds': [.1, .5, .95],
        'cic_quantiles': [.2, .8],
        'risk': .1,
        'delta': .05,
        'cic_method': 'cp',
        'paired_accuracy_tolerance': .01,
        'corrector_target': 'future_gain',
        'cost_weight': .5,
        'terminal_score': 'learned_error_risk',
        'terminal_risk_epochs': 2,
        'terminal_risk_learning_rate': .03,
        'per_sample_budget_exit': 2,
        'mean_cost_exit': 1,
        'batch_size': 4,
        'threads': 1,
        'seed': 42,
    }
    output = tmp_path / 'm2'
    metrics = run_m2_protocol(
        tmp_path / 'base', prepared, output, config, run_id='m2')
    assert metrics['protocol_roles_complete'] is True
    assert metrics['test']['window_count'] == 3
    assert metrics['test']['seed'] == 42
    assert metrics['paper_final_eligible'] is False
    assert (output / 'frozen_policy.json').is_file()
    result = verify_m2_run(output)
    assert result['status'] == 'PASS_M2_FROZEN_SMOKE'
    assert result['risk_certificate'] is False


def test_paired_selection_rejects_cost_or_accuracy_dominated_route():
    base = dict(
        threshold=.5,
        overall_accuracy=.90,
        mean_total_macs=100.,
    )
    candidates = [
        dict(threshold=.3, overall_accuracy=.895, mean_total_macs=90.),
        dict(threshold=.4, overall_accuracy=.92, mean_total_macs=101.),
        dict(threshold=.6, overall_accuracy=.88, mean_total_macs=80.),
    ]
    selected, metadata = select_paired_corrected_candidate(
        base, candidates, .01)
    assert selected['threshold'] == .3
    assert metadata['fallback'] is False
    assert metadata['eligible_candidate_count'] == 1

    selected, metadata = select_paired_corrected_candidate(
        base,
        [dict(threshold=.4, overall_accuracy=.98, mean_total_macs=101.)],
        .01,
    )
    assert selected is None
    assert metadata['fallback'] is True
