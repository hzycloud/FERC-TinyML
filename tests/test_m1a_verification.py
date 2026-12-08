import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_run(tmp_path, *, final_test_evaluated=False, test_data_used=False):
    run = tmp_path / 'run'
    run.mkdir()
    thresholds = {
        'development_only': True,
        'protocol_eligible': False,
        'fits': {
            '0.10': {'exits': [{'qhat': .5}, {'qhat': .6}, {'qhat': .7}]},
            '0.05': {'exits': [{'qhat': .4}, {'qhat': .5}, {'qhat': .6}]},
        },
    }
    metrics = {
        'stage': 'M1A_DEVELOPMENT_CP_SMOKE',
        'final_protocol_eligible': False,
        'final_test_evaluated': final_test_evaluated,
        'test_data_used': test_data_used,
        'fit_subjects': [1],
        'evaluation_subjects': [2],
        'fit_samples': 1,
        'evaluation_samples': 2,
        'evaluations': {
            alpha: {'exits': [
                {'coverage': .9, 'mean_size': 1., 'empty_rate': .1}
                for _ in range(3)]}
            for alpha in ('0.10', '0.05')
        },
    }
    (run / 'conformal_thresholds.json').write_text(json.dumps(thresholds))
    (run / 'metrics.json').write_text(json.dumps(metrics))
    arrays = {
        'labels': np.array([0, 1]),
        'ids': np.array(['a', 'b']),
        'subject': np.array([2, 2]),
    }
    for alpha, start in (('0.10', .5), ('0.05', .4)):
        arrays[f'qhat_{alpha}'] = np.array([start, start + .1, start + .2])
        for exit_index in range(3):
            arrays[f'set_{alpha}_exit_{exit_index}'] = np.zeros(
                (2, 6), dtype=bool)
    np.savez_compressed(run / 'prediction_sets.npz', **arrays)
    names = ('conformal_thresholds.json', 'metrics.json', 'prediction_sets.npz')
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M1A_DEVELOPMENT_CP_SMOKE',
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': final_test_evaluated,
        'test_data_used': test_data_used,
        'artifacts': {name: sha(run / name) for name in names},
    }
    (run / 'manifest.json').write_text(json.dumps(manifest))
    return run


def test_verifier_accepts_development_only_run(tmp_path):
    from ferc_tinyml.m1a_verification import verify_m1a_run

    result = verify_m1a_run(make_run(tmp_path))
    assert result['status'] == 'PASS_M1A_DEVELOPMENT_CP'
    assert result['final_protocol_eligible'] is False
    assert result['test_data_used'] is False
    assert result['evaluation_subjects'] == [2]


@pytest.mark.parametrize('field', ['final_test_evaluated', 'test_data_used'])
def test_verifier_rejects_any_test_access(tmp_path, field):
    from ferc_tinyml.m1a_verification import verify_m1a_run

    run = make_run(tmp_path, **{field: True})
    with pytest.raises(ValueError, match='test'):
        verify_m1a_run(run)
