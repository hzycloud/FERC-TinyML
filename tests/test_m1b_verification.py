import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_m1b_run(tmp_path, *, test_data_used=False):
    run = tmp_path / 'run'
    run.mkdir()
    torch.save(
        {
            'spec': {'exit_count': 3, 'feature_count': 9, 'scale': .25},
            'state_dict': {},
        },
        run / 'corrector.pt',
    )
    thresholds = {
        'cp_protocol_eligible': False,
        'cp_qhats': [.7, .5, .4],
        'tune_subjects': [2],
        'evaluation_subjects': [3],
        'base_selected_threshold': .5,
        'corrected_selected_threshold': .6,
    }
    metrics = {
        'final_test_evaluated': False,
        'test_data_used': test_data_used,
        'final_protocol_eligible': False,
        'risk_certificate': False,
        'subjects': {
            'corrector_fit': [1],
            'threshold_tune': [2],
            'evaluation': [3],
            'cp_fit': [4],
        },
        'data_counts': {'evaluation': 2},
        'training': {
            'scope': 'EEFP-inspired future-exit-gain correction',
            'parameter_count': 20,
        },
        'evaluation': {
            'effect_corrected_minus_base': {
                'overall_accuracy': 0.0,
                'mean_total_macs': -1.0,
            },
        },
    }
    np.savez_compressed(
        run / 'evaluation_scores.npz',
        labels=np.array([0, 1]),
        ids=np.array(['a', 'b']),
        subject=np.array([3, 3]),
        exit_predictions=np.zeros((3, 2), dtype=np.int64),
        base_scores=np.full((3, 2), .5),
        gain_probability=np.array([[.2, .3], [.1, .1], [np.nan, np.nan]]),
        corrected_scores=np.full((3, 2), .5),
        future_gain_targets=np.zeros((3, 2), dtype=bool),
        base_exits=np.array([0, 1]),
        corrected_exits=np.array([1, 2]),
    )
    (run / 'thresholds.json').write_text(json.dumps(thresholds))
    (run / 'metrics.json').write_text(json.dumps(metrics))
    names = (
        'thresholds.json', 'corrector.pt', 'evaluation_scores.npz',
        'metrics.json',
    )
    manifest = {
        'status': 'COMPLETED',
        'stage': 'M1B_EEFP_CP_DEVELOPMENT_SMOKE',
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': test_data_used,
        'commit': 'abc',
        'working_tree_dirty': False,
        'artifacts': {name: sha(run / name) for name in names},
    }
    (run / 'manifest.json').write_text(json.dumps(manifest))
    return run


def test_m1b_verifier_accepts_development_run(tmp_path):
    from ferc_tinyml.m1b_verification import verify_m1b_run

    result = verify_m1b_run(make_m1b_run(tmp_path))
    assert result['status'] == 'PASS_M1B_DEVELOPMENT_EEFP_CP'
    assert result['working_tree_dirty'] is False


def test_m1b_verifier_rejects_test_access(tmp_path):
    from ferc_tinyml.m1b_verification import verify_m1b_run

    with pytest.raises(ValueError, match='test'):
        verify_m1b_run(make_m1b_run(tmp_path, test_data_used=True))
