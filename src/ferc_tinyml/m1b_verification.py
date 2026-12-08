"""Verify a development-only M1B corrected-score run."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_m1b_run(directory):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M1B run is not complete')
    if manifest.get('stage') != 'M1B_EEFP_CP_DEVELOPMENT_SMOKE':
        raise ValueError('Unexpected M1B stage')
    if manifest.get('final_test_evaluated') or manifest.get('test_data_used'):
        raise ValueError('M1B verifier rejects any test-data access')
    if manifest.get('development_only') is not True:
        raise ValueError('M1B smoke must remain development-only')
    if manifest.get('final_protocol_eligible') is not False:
        raise ValueError('M1B smoke cannot claim final eligibility')
    for name, expected in manifest.get('artifacts', {}).items():
        if _sha256(directory / name) != expected:
            raise ValueError(f'SHA256 mismatch: {name}')

    metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    thresholds = json.loads(
        (directory / 'thresholds.json').read_text(encoding='utf-8'))
    if metrics.get('final_test_evaluated') or metrics.get('test_data_used'):
        raise ValueError('M1B metrics declare test-data access')
    if metrics.get('final_protocol_eligible') is not False:
        raise ValueError('M1B metrics cannot be final-protocol eligible')
    if metrics.get('risk_certificate') is not False:
        raise ValueError('M1B correction is not a CIC risk certificate')
    if thresholds.get('cp_protocol_eligible') is not False:
        raise ValueError('Development CP thresholds cannot be final eligible')

    subject_groups = metrics['subjects']
    groups = [
        set(subject_groups['corrector_fit']),
        set(subject_groups['threshold_tune']),
        set(subject_groups['evaluation']),
        set(subject_groups['cp_fit']),
    ]
    for index, group in enumerate(groups):
        if not group:
            raise ValueError('M1B subject group is empty')
        for other in groups[index + 1:]:
            if group & other:
                raise ValueError('M1B subject roles overlap')
    if thresholds['tune_subjects'] != subject_groups['threshold_tune']:
        raise ValueError('Threshold tune subjects changed')
    if thresholds['evaluation_subjects'] != subject_groups['evaluation']:
        raise ValueError('Evaluation subjects changed')

    qhats = np.asarray(thresholds['cp_qhats'], dtype=np.float64)
    if qhats.shape != (3,) or not np.isfinite(qhats).all() or np.any(qhats < 0) or np.any(qhats > 1):
        raise ValueError('Invalid per-exit conformal qhats')
    checkpoint = torch.load(
        directory / 'corrector.pt', map_location='cpu', weights_only=True)
    spec = checkpoint['spec']
    if spec['exit_count'] != 3 or spec['feature_count'] != 9:
        raise ValueError('Unexpected corrector specification')
    if metrics['training']['scope'] != 'EEFP-inspired future-exit-gain correction':
        raise ValueError('M1B method scope changed')

    with np.load(directory / 'evaluation_scores.npz', allow_pickle=False) as arrays:
        samples = len(arrays['labels'])
        if samples != metrics['data_counts']['evaluation']:
            raise ValueError('Evaluation sample count mismatch')
        for name in (
            'exit_predictions', 'base_scores', 'gain_probability',
            'corrected_scores', 'future_gain_targets',
        ):
            if arrays[name].shape != (3, samples):
                raise ValueError(f'Unexpected array shape: {name}')
        if any(len(arrays[name]) != samples for name in (
            'labels', 'ids', 'subject', 'base_exits', 'corrected_exits'
        )):
            raise ValueError('Evaluation metadata length mismatch')
        if not np.isfinite(arrays['base_scores']).all():
            raise ValueError('Nonfinite base score')
        if not np.isfinite(arrays['gain_probability'][:-1]).all():
            raise ValueError('Nonfinite gain probability')
        if not np.isfinite(arrays['corrected_scores']).all():
            raise ValueError('Nonfinite corrected score')
        if np.any(arrays['base_exits'] < 0) or np.any(arrays['base_exits'] > 2):
            raise ValueError('Invalid base route exit')
        if np.any(arrays['corrected_exits'] < 0) or np.any(arrays['corrected_exits'] > 2):
            raise ValueError('Invalid corrected route exit')

    return {
        'status': 'PASS_M1B_DEVELOPMENT_EEFP_CP',
        'development_only': True,
        'final_protocol_eligible': False,
        'final_test_evaluated': False,
        'test_data_used': False,
        'source_commit': manifest.get('commit'),
        'working_tree_dirty': manifest.get('working_tree_dirty'),
        'subjects': subject_groups,
        'data_counts': metrics['data_counts'],
        'base_threshold': thresholds['base_selected_threshold'],
        'corrected_threshold': thresholds['corrected_selected_threshold'],
        'effect': metrics['evaluation']['effect_corrected_minus_base'],
        'parameter_count': metrics['training']['parameter_count'],
        'artifact_hashes': {
            'manifest': _sha256(manifest_path),
            **manifest['artifacts'],
        },
    }
