"""Structural verification for the M1A development conformal smoke."""
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_m1a_run(directory):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M1A run is not complete')
    if manifest.get('stage') != 'M1A_DEVELOPMENT_CP_SMOKE':
        raise ValueError('Unexpected M1A stage')
    if manifest.get('final_test_evaluated') or manifest.get('test_data_used'):
        raise ValueError('M1A verifier rejects any test-data access')
    for name, expected in manifest.get('artifacts', {}).items():
        actual = _sha256(directory / name)
        if actual != expected:
            raise ValueError(f'SHA256 mismatch: {name}')

    metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    thresholds = json.loads(
        (directory / 'conformal_thresholds.json').read_text(encoding='utf-8'))
    if metrics.get('final_test_evaluated') or metrics.get('test_data_used'):
        raise ValueError('M1A metrics declare test-data access')
    if metrics.get('final_protocol_eligible') is not False:
        raise ValueError('Development smoke cannot be final-protocol eligible')
    if thresholds.get('development_only') is not True:
        raise ValueError('Expected development-only conformal calibration')
    if thresholds.get('protocol_eligible') is not False:
        raise ValueError('Development smoke cannot claim final eligibility')
    if not metrics.get('fit_subjects') or not metrics.get('evaluation_subjects'):
        raise ValueError('Conformal development subjects are missing')
    if set(metrics['fit_subjects']) & set(metrics['evaluation_subjects']):
        raise ValueError('CP fit and evaluation subjects overlap')
    if metrics.get('fit_samples', 0) <= 0 or metrics.get('evaluation_samples', 0) <= 0:
        raise ValueError('CP fit/evaluation samples must be nonempty')

    with np.load(directory / 'prediction_sets.npz', allow_pickle=False) as sets:
        samples = len(sets['labels'])
        if samples != metrics['evaluation_samples']:
            raise ValueError('Prediction-set sample count mismatch')
        for alpha, fit in thresholds['fits'].items():
            qhat = sets[f'qhat_{alpha}']
            if qhat.shape != (len(fit['exits']),):
                raise ValueError('Per-exit qhat count mismatch')
            if not np.isfinite(qhat).all() or np.any(qhat < 0) or np.any(qhat > 1):
                raise ValueError('Invalid conformal qhat')
            for exit_index in range(len(fit['exits'])):
                values = sets[f'set_{alpha}_exit_{exit_index}']
                if values.shape != (samples, 6) or values.dtype != np.bool_:
                    raise ValueError('Invalid prediction-set tensor')
            evaluation = metrics['evaluations'][alpha]['exits']
            if len(evaluation) != len(fit['exits']):
                raise ValueError('Evaluation exit count mismatch')
            for row in evaluation:
                if not 0 <= row['coverage'] <= 1 or row['mean_size'] < 0:
                    raise ValueError('Invalid prediction-set metric')

    return {
        'status': 'PASS_M1A_DEVELOPMENT_CP',
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': False,
        'fit_subjects': metrics['fit_subjects'],
        'evaluation_subjects': metrics['evaluation_subjects'],
        'fit_samples': metrics['fit_samples'],
        'evaluation_samples': metrics['evaluation_samples'],
        'alphas': sorted(thresholds['fits'], key=float, reverse=True),
        'artifact_hashes': {
            'manifest': _sha256(manifest_path),
            **manifest['artifacts'],
        },
    }
