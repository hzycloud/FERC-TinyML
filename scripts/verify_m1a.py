"""Verify an M1A development CP run and write its acceptance record."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.m1a_verification import verify_m1a_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/m1a_acceptance.json'))
    args = parser.parse_args()
    result = verify_m1a_run(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
