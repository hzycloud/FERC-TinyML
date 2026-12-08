"""Structural verification for the frozen EEFP-CIC UCI smoke."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .final_roles import FINAL_ROLES, validate_subject_roles


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_m2_run(directory):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M2 run is not complete')
    if manifest.get('stage') not in (
        'M2_EEFP_CIC_FROZEN_SMOKE',
        'M2_EEFP_CIC_FROZEN_UCI_SMOKE',
    ):
        raise ValueError('Unexpected M2 stage')
    if not manifest.get('test_inputs_loaded_after_freeze'):
        raise ValueError('M2 test inputs were not declared post-freeze')
    if manifest.get('paper_final_eligible') is not False:
        raise ValueError('Single-seed smoke cannot claim paper-final eligibility')
    for name, expected in manifest.get('artifacts', {}).items():
        if _sha256(directory / name) != expected:
            raise ValueError(f'SHA256 mismatch: {name}')

    thresholds = json.loads(
        (directory / 'thresholds.json').read_text(encoding='utf-8'))
    frozen_path = directory / 'frozen_policy.json'
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
    if _sha256(frozen_path) != manifest.get('freeze_sha256'):
        raise ValueError('Frozen policy hash mismatch')
    if frozen.get('status') != 'FROZEN_BEFORE_TEST':
        raise ValueError('Missing pre-test freeze marker')
    if metrics.get('paper_final_eligible') is not False:
        raise ValueError('M2 metrics cannot claim paper-final eligibility')
    if metrics.get('risk_certificate') is not False:
        raise ValueError('Dependent UCI windows cannot carry an IID certificate')
    if metrics.get('statistical_guarantee_applicable_to_har') is not False:
        raise ValueError('UCI result incorrectly claims finite-sample guarantee')
    if metrics.get('freeze', {}).get('status') != 'FROZEN_BEFORE_TEST':
        raise ValueError('Metrics lack the freeze declaration')
    if metrics['freeze'].get('sha256') != manifest.get('freeze_sha256'):
        raise ValueError('Metrics and manifest freeze hashes differ')

    observed_subjects = {
        int(subject)
        for role in frozen['roles'].values()
        for subject in role
    }
    normalized = validate_subject_roles(frozen['roles'], observed_subjects)
    if normalized != frozen['roles']:
        raise ValueError('Frozen roles are not normalized')
    if frozen['roles'] != thresholds['roles']:
        raise ValueError('Threshold and frozen role maps differ')
    if frozen['qhats'] != thresholds['qhats']:
        raise ValueError('Frozen qhats changed')
    if frozen['base_route_threshold'] != thresholds['base_selected_route_threshold']:
        raise ValueError('Frozen base route threshold changed')
    if frozen['corrected_route_threshold'] != thresholds['corrected_selected_route_threshold']:
        raise ValueError('Frozen corrected route threshold changed')
    has_pairing = 'eefp_active' in frozen or 'eefp_active' in thresholds
    if has_pairing:
        for key in ('eefp_active', 'corrected_route_source'):
            if key not in frozen or key not in thresholds:
                raise ValueError('Incomplete paired-selection metadata')
            if frozen[key] != thresholds[key]:
                raise ValueError(f'Frozen {key} changed')
        paired = thresholds.get('paired_selection')
        if not isinstance(paired, dict) or (
            paired.get('fallback') == thresholds['eefp_active']
        ):
            raise ValueError('Paired-selection fallback flag is inconsistent')
    has_target = 'corrector_target' in frozen or 'corrector_target' in thresholds
    if has_target:
        for key in ('corrector_target', 'cost_weight'):
            if key not in frozen or key not in thresholds:
                raise ValueError('Incomplete corrector-target metadata')
            if frozen[key] != thresholds[key]:
                raise ValueError(f'Frozen {key} changed')
        if 'cost_weight_grid' in frozen:
            grid = frozen['cost_weight_grid']
            if not grid or frozen['cost_weight'] not in grid:
                raise ValueError('Selected cost weight is outside its grid')
    has_terminal = 'terminal_score' in frozen or 'terminal_score' in thresholds
    if has_terminal:
        for key in ('terminal_score', 'risk_score_sha256'):
            if key not in frozen or key not in thresholds:
                raise ValueError('Incomplete terminal-score metadata')
            if frozen[key] != thresholds[key]:
                raise ValueError(f'Frozen {key} changed')
        if thresholds['terminal_score'] == 'learned_error_risk':
            if 'risk_score.pt' not in manifest.get('artifacts', {}):
                raise ValueError('Learned terminal-risk checkpoint is missing')
            if _sha256(directory / 'risk_score.pt') != frozen['risk_score_sha256']:
                raise ValueError('Terminal-risk checkpoint hash changed')
    if frozen['base_cic_threshold'] != thresholds['cic_calibration']['base']['threshold']:
        raise ValueError('Frozen base CIC threshold changed')
    if frozen['corrected_cic_threshold'] != thresholds['cic_calibration']['corrected']['threshold']:
        raise ValueError('Frozen corrected CIC threshold changed')

    with np.load(directory / 'test_routes.npz', allow_pickle=False) as routes:
        samples = len(routes['labels'])
        if samples != metrics['test']['window_count']:
            raise ValueError('Test window count mismatch')
        for name in (
            'base_predictions', 'corrected_predictions', 'base_scores',
            'corrected_scores', 'base_exits', 'corrected_exits',
            'base_macs', 'corrected_macs', 'B0_accepted', 'B1_accepted',
            'B2_accepted', 'P_accepted',
        ):
            if len(routes[name]) != samples:
                raise ValueError(f'Unexpected route length: {name}')
        if not np.isfinite(routes['base_scores']).all():
            raise ValueError('Nonfinite base score')
        if not np.isfinite(routes['corrected_scores']).all():
            raise ValueError('Nonfinite corrected score')
        for name in ('base_exits', 'corrected_exits'):
            if np.any(routes[name] < 0) or np.any(routes[name] > 2):
                raise ValueError(f'Invalid exit in {name}')
        base_threshold = frozen['base_cic_threshold']
        corrected_threshold = frozen['corrected_cic_threshold']
        expected_b2 = (
            np.zeros(samples, dtype=bool) if base_threshold is None
            else routes['base_scores'] <= base_threshold)
        expected_p = (
            np.zeros(samples, dtype=bool) if corrected_threshold is None
            else routes['corrected_scores'] <= corrected_threshold)
        if not np.array_equal(routes['B2_accepted'], expected_b2):
            raise ValueError('B2 acceptance does not match frozen CIC threshold')
        if not np.array_equal(routes['P_accepted'], expected_p):
            raise ValueError('P acceptance does not match frozen CIC threshold')
        if thresholds.get('eefp_active') is False:
            if frozen['base_route_threshold'] != frozen['corrected_route_threshold']:
                raise ValueError('Fallback route thresholds differ')
            if frozen['base_cic_threshold'] != frozen['corrected_cic_threshold']:
                raise ValueError('Fallback CIC thresholds differ')
            for base_name, corrected_name in (
                ('base_predictions', 'corrected_predictions'),
                ('base_scores', 'corrected_scores'),
                ('base_exits', 'corrected_exits'),
                ('base_macs', 'corrected_macs'),
            ):
                if not np.array_equal(routes[base_name], routes[corrected_name]):
                    raise ValueError('Fallback P route does not equal B2 route')

    variants = {}
    for variant in ('B0', 'B1', 'B2', 'P'):
        row = metrics['test']['metrics'][variant]
        if row['risk_certificate'] is not False:
            raise ValueError(f'{variant} incorrectly claims a risk certificate')
        variants[variant] = {
            'accuracy': row['accuracy'],
            'acceptance_rate': row['acceptance_rate'],
            'selective_risk': row['selective_risk'],
            'mean_total_macs_all': row['mean_total_macs_all'],
        }
    return {
        'status': 'PASS_M2_FROZEN_SMOKE',
        'source_commit': manifest.get('commit'),
        'working_tree_dirty': manifest.get('working_tree_dirty'),
        'roles': normalized,
        'test_windows': metrics['test']['window_count'],
        'test_subjects': metrics['test']['subject_count'],
        'cic_null': {
            'B2': metrics['test']['metrics']['B2']['cic_null'],
            'P': metrics['test']['metrics']['P']['cic_null'],
        },
        'test_variants': variants,
        'paper_final_eligible': False,
        'risk_certificate': False,
        'hardware_status': metrics['hardware_status'],
        'artifact_hashes': {
            'manifest': _sha256(manifest_path),
            **manifest['artifacts'],
        },
    }
