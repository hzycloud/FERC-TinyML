"""Run the M1B development-only EEFP conformal-score smoke."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.m1b_experiment import run_m1b_smoke


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p2-run', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/m1b.yaml'))
    parser.add_argument(
        '--output', type=Path,
        default=Path('results/m1b-eefp-cp-uci-development'))
    parser.add_argument('--run-id', default='m1b-eefp-cp-uci-development')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    result = run_m1b_smoke(
        args.p2_run,
        args.prepared,
        args.output,
        config,
        args.run_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
