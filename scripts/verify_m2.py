"""Verify an M2 frozen protocol run and write its acceptance record."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.m2_verification import verify_m2_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/m2_acceptance.json'))
    args = parser.parse_args()
    result = verify_m2_run(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
