"""Verify five-seed M3 study outputs and all completed M2 children."""
import hashlib
import json
from pathlib import Path

from .m2_verification import verify_m2_run


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve_run(study_directory, record):
    value = record.get('protocol_run') or record.get('directory')
    if not value:
        raise ValueError('M3 run record has no protocol directory')
    path = Path(value)
    if not path.is_absolute():
        path = study_directory.parent / path
    return path.resolve()


def verify_m3_study(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M3 study manifest is incomplete')
    if manifest.get('stage') != 'M3_UCI_FIVE_SEED_STABILITY':
        raise ValueError('Unexpected M3 stage')
    if summary.get('seed_count') != 5 or len(summary.get('seeds', [])) != 5:
        raise ValueError('M3 must contain exactly five seeds')
    if summary['seeds'] != manifest['seeds']:
        raise ValueError('Study and summary seed lists differ')
    for name, digest in manifest.get('artifacts', {}).items():
        if _sha256(directory / name) != digest:
            raise ValueError(f'M3 artifact hash mismatch: {name}')

    runs = manifest.get('runs', [])
    if [run['seed'] for run in runs] != summary['seeds']:
        raise ValueError('M3 run records do not match predeclared seeds')
    children = []
    for record in runs:
        run_directory = _resolve_run(directory, record)
        child = verify_m2_run(run_directory)
        if child['source_commit'] != summary['runs'][len(children)]['source_commit']:
            raise ValueError('M3 M2 source commit differs from summary')
        if child['working_tree_dirty'] is not False:
            raise ValueError('M3 child M2 run was not produced from a clean tree')
        children.append((run_directory, child))

    criteria = summary['success_protocol']['criteria']
    required = summary['success_protocol']['required_positive_seeds']
    stable = all(value >= required for value in criteria.values())
    expected_status = (
        'PASS_M3_UCI_STABILITY' if stable else 'FAIL_M3_UCI_STABILITY')
    if summary['status'] != expected_status:
        raise ValueError('M3 summary status disagrees with predeclared criteria')
    if manifest['summary_status'] != summary['status']:
        raise ValueError('M3 manifest and summary status disagree')
    if not summary.get('variant_summary'):
        raise ValueError('M3 variant summary is missing')
    if summary['subject_cluster_bootstrap']['accuracy']['replications'] != 2000:
        raise ValueError('Unexpected M3 bootstrap replication count')
    if summary['subject_cluster_bootstrap']['accuracy']['clusters'] != 9:
        raise ValueError('Unexpected M3 test-subject cluster count')

    return {
        'status': 'PASS_M3_STRUCTURAL_VERIFICATION',
        'study_status': summary['status'],
        'analysis_commit': manifest.get('analysis_commit'),
        'analysis_working_tree_dirty': manifest.get(
            'analysis_working_tree_dirty'),
        'seeds': summary['seeds'],
        'criteria': criteria,
        'criteria_required_positive_seeds': required,
        'subject_cluster_bootstrap': summary['subject_cluster_bootstrap'],
        'variant_summary': summary['variant_summary'],
        'child_source_commits': sorted({
            child['source_commit'] for _, child in children
        }),
        'child_all_clean': all(
            child['working_tree_dirty'] is False for _, child in children),
        'paper_final_eligible': False,
        'risk_certificate': False,
        'artifact_hashes': {
            'manifest': _sha256(directory / 'manifest.json'),
            **manifest['artifacts'],
        },
    }
