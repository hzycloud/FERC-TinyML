"""Verify MotionSense five-seed M5 confirmation results."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.m5_motionsense_verification import verify_m5_motionsense


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/m5_motionsense_five_seed_acceptance.json'))
    args = parser.parse_args()
    result = verify_m5_motionsense(args.study)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
