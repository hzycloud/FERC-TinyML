"""Run the complete frozen EEFP-CIC UCI protocol."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.m2_experiment import run_m2_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p2-run', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/m2.yaml'))
    parser.add_argument(
        '--output', type=Path,
        default=Path('results/m2-eefp-cic-uci-seed42'))
    parser.add_argument('--run-id', default='m2-eefp-cic-uci-seed42')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    result = run_m2_protocol(
        args.p2_run,
        args.prepared,
        args.output,
        config,
        args.run_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
