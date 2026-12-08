"""Verify P8 artifacts and write a clean-environment acceptance record."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from ferc_tinyml.paper_artifacts import verify_paper_artifacts  # noqa: E402


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    result = verify_paper_artifacts(ROOT)
    status_before = subprocess.check_output(
        ['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip()
    revision = subprocess.check_output(
        ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    acceptance = {
        'status': result['status'],
        'verification_commit': revision,
        'verification_working_tree_dirty': bool(status_before),
        'source_revisions': result['source_revisions'],
        'source_counts': result['source_counts'],
        'output_files': len(result['outputs']),
        'hardware_status': result['hardware_status'],
        'null_policy_visibility': {
            'B2': 'ZERO_ACCEPTANCE_AND_UNDEFINED_RISK',
            'P': 'ZERO_ACCEPTANCE_AND_UNDEFINED_RISK',
        },
        'artifact_hashes': {
            'result_index': _sha256(
                ROOT / 'papers' / 'result_index.json'),
            'results_summary': _sha256(
                ROOT / 'reports' / 'results_summary.md'),
            'contributions': _sha256(
                ROOT / 'docs' / 'paper_contributions_draft.md'),
            'figure_manifest': _sha256(
                ROOT / 'papers' / 'figures' / 'manifest.json'),
        },
    }
    output = ROOT / 'reports' / 'p8_acceptance.json'
    output.write_text(
        json.dumps(acceptance, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    print(json.dumps({
        'status': acceptance['status'],
        'verification_commit': revision,
        'verification_working_tree_dirty': bool(status_before),
        'output_files': acceptance['output_files'],
        'hardware_status': acceptance['hardware_status'],
    }, indent=2))


if __name__ == '__main__':
    main()
