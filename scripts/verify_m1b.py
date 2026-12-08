"""Verify an M1B development run and write its acceptance record."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.m1b_verification import verify_m1b_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/m1b_acceptance.json'))
    args = parser.parse_args()
    result = verify_m1b_run(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
