"""Verify the exploratory M4A paired-pilot replay."""
import hashlib
import json
from pathlib import Path

from .m2_verification import verify_m2_run


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_m4a_study(directory, expected_stage='M4A_UCI_PAIRED_PILOT_REPLAY',
                     expected_study_label='M4A',
                     expected_confirmatory='WISDM_PENDING'):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M4A study is incomplete')
    if manifest.get('stage') != expected_stage:
        raise ValueError('Unexpected M4A stage')
    if manifest.get('exploratory_reuse_of_uci_test') is not True:
        raise ValueError('M4A must disclose exploratory test reuse')
    if manifest.get('paper_final_eligible') is not False:
        raise ValueError('M4A replay cannot be paper-final eligible')
    if manifest.get('confirmatory_experiment') != expected_confirmatory:
        raise ValueError('M4A confirmatory status changed')
    if summary.get('exploratory_reuse_of_uci_test') is not True:
        raise ValueError('M4A summary does not disclose exploratory test reuse')
    for name, expected in manifest.get('artifacts', {}).items():
        if _sha256(directory / name) != expected:
            raise ValueError(f'M4A artifact hash mismatch: {name}')

    runs = manifest.get('runs', [])
    if [run['seed'] for run in runs] != summary['seeds']:
        raise ValueError('M4A run seeds differ from the summary')
    activation_by_seed = {
        row['seed']: row['eefp_active'] for row in summary['seed_metrics']
    }
    children = []
    for record in runs:
        run_directory = directory.parent / record['protocol_run']
        child = verify_m2_run(run_directory)
        if child['working_tree_dirty'] is not False:
            raise ValueError('M4A child was not produced from a clean tree')
        if record['eefp_active'] != activation_by_seed[record['seed']]:
            raise ValueError('M4A activation flag differs from summary')
        children.append(child)
    if summary['eefp_activation_count'] + summary['eefp_fallback_count'] != 5:
        raise ValueError('M4A activation accounting is incomplete')

    required = summary['success_protocol']['required_positive_seeds']
    stable = all(
        value >= required
        for value in summary['success_protocol']['criteria'].values()
    )
    expected_status = (
        f'PASS_{expected_study_label}_UCI_STABILITY'
        if stable else f'FAIL_{expected_study_label}_UCI_STABILITY')
    if summary['status'] != expected_status:
        raise ValueError('M4A summary status disagrees with its criteria')

    return {
        'status': f'PASS_{expected_study_label}_STRUCTURAL_VERIFICATION',
        'study_status': summary['status'],
        'analysis_commit': manifest.get('analysis_commit'),
        'analysis_working_tree_dirty': manifest.get(
            'analysis_working_tree_dirty'),
        'seeds': summary['seeds'],
        'criteria': summary['success_protocol']['criteria'],
        'eefp_activation_count': summary['eefp_activation_count'],
        'eefp_fallback_count': summary['eefp_fallback_count'],
        'subject_cluster_bootstrap': summary['subject_cluster_bootstrap'],
        'variant_summary': summary['variant_summary'],
        'child_source_commits': sorted({
            child['source_commit'] for child in children
        }),
        'child_all_clean': all(
            child['working_tree_dirty'] is False for child in children),
        'exploratory_reuse_of_uci_test': True,
        'paper_final_eligible': False,
        'risk_certificate': False,
        'artifact_hashes': {
            'manifest': _sha256(directory / 'manifest.json'),
            **manifest['artifacts'],
        },
    }
