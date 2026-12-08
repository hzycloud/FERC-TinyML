"""Build or verify the deterministic P8 paper artifact bundle."""
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from ferc_tinyml.paper_artifacts import (  # noqa: E402
    build_paper_artifacts,
    verify_paper_artifacts,
)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rebuild', action='store_true',
                      help='regenerate committed P8 artifacts')
    mode.add_argument('--check', action='store_true',
                      help='rebuild in a temporary tree and compare bytes')
    args = parser.parse_args()
    if args.check:
        result = verify_paper_artifacts(ROOT)
        action = 'CHECK'
    else:
        result = build_paper_artifacts(ROOT)
        action = 'REBUILD'
    print(json.dumps({
        'action': action,
        'status': result['status'],
        'source_revisions': result['source_revisions'],
        'source_counts': result['source_counts'],
        'output_files': len(result['outputs']),
        'hardware_status': result['hardware_status'],
    }, indent=2))


if __name__ == '__main__':
    main()
