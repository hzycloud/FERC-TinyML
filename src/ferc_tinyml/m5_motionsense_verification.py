"""Verify MotionSense five-seed M5 confirmation artifacts."""
import hashlib
import json
from pathlib import Path

from .m2_verification import verify_m2_run


MOTIONSENSE_TEST_SUBJECTS = [10, 16, 17, 19, 20]
M5_ARTIFACTS = {
    'summary.json',
    'summary.md',
    'seed_metrics.csv',
    'subject_metrics.csv',
    'subject_cluster_effects.csv',
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_m5_motionsense(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'COMPLETED':
        raise ValueError('M5 study is incomplete')
    if manifest.get('stage') != 'M5_MOTIONSENSE_FIVE_SEED_CONFIRMATION':
        raise ValueError('Unexpected M5 stage')
    if summary.get('dataset') != 'motionsense':
        raise ValueError('M5 is not a MotionSense study')
    if summary.get('confirmatory_dataset') is not True:
        raise ValueError('M5 dataset is not marked confirmatory')
    if summary.get('seed_count') != 5:
        raise ValueError('M5 requires five seeds')
    if manifest.get('working_tree_dirty') is not False:
        raise ValueError('M5 study was not produced from a clean tree')
    if not manifest.get('source_commit'):
        raise ValueError('M5 study lacks a source revision')
    artifact_names = set(manifest.get('artifacts', {}))
    if artifact_names != M5_ARTIFACTS:
        raise ValueError('Unexpected M5 artifact set')
    for name, expected in manifest.get('artifacts', {}).items():
        if _sha256(directory / name) != expected:
            raise ValueError(f'M5 artifact hash mismatch: {name}')
    runs = manifest.get('runs', [])
    if len(runs) != 5 or len({run.get('seed') for run in runs}) != 5:
        raise ValueError('M5 requires five runs with unique seeds')
    if [run['seed'] for run in runs] != summary['seeds']:
        raise ValueError('M5 run seeds disagree with summary')
    children = []
    for record in runs:
        run_dir = directory.parent / record['protocol_run']
        child = verify_m2_run(run_dir)
        if child['working_tree_dirty'] is not False:
            raise ValueError('M5 child was not produced from a clean tree')
        if child['test_subjects'] != 5:
            raise ValueError('Unexpected MotionSense test-subject count')
        if child.get('roles', {}).get('test') != MOTIONSENSE_TEST_SUBJECTS:
            raise ValueError('Unexpected MotionSense test subjects')
        children.append(child)
    if len({child['source_commit'] for child in children}) != 1:
        raise ValueError('M5 seeds used different source revisions')
    required = summary['success_protocol']['required_positive_seeds']
    stable = all(
        value >= required
        for value in summary['success_protocol']['criteria'].values())
    expected_status = (
        'PASS_M5_MOTIONSENSE_STABILITY'
        if stable else 'FAIL_M5_MOTIONSENSE_STABILITY')
    if summary['status'] != expected_status:
        raise ValueError('M5 status disagrees with predeclared criteria')
    return {
        'status': 'PASS_M5_MOTIONSENSE_STRUCTURAL_VERIFICATION',
        'study_status': summary['status'],
        'dataset': 'motionsense',
        'seeds': summary['seeds'],
        'source_commit': manifest.get('source_commit'),
        'working_tree_dirty': manifest.get('working_tree_dirty'),
        'criteria': summary['success_protocol']['criteria'],
        'variant_summary': summary['variant_summary'],
        'subject_cluster_bootstrap': summary['subject_cluster_bootstrap'],
        'seed_metrics': summary['seed_metrics'],
        'test_subjects': 5,
        'test_windows': sum(child['test_windows'] for child in children),
        'paper_final_eligible': False,
        'risk_certificate': False,
        'artifact_hashes': {
            'manifest': _sha256(directory / 'manifest.json'),
            **manifest['artifacts'],
        },
    }

