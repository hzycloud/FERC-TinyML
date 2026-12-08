"""Repeat the archived five-seed same-backbone final-only comparison."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.final_only_comparison import run_final_only_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('results/m5-motionsense-five-seed'))
    parser.add_argument('--prepared', type=Path, default=Path('data/prepared/motionsense'))
    parser.add_argument('--output', type=Path, default=Path('results/final-only-motionsense'))
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    result = run_final_only_comparison(args.study, args.prepared, args.output, args.batch_size)
    print(json.dumps({k: result[k] for k in ('status', 'variant_means', 'P_vs_full')}, indent=2))


if __name__ == '__main__':
    main()
