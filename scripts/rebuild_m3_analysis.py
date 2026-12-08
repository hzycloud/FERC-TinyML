"""Rebuild M3 tables from five existing completed M2 runs."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml

from ferc_tinyml.m3_experiment import write_m3_analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/m3.yaml'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--run-prefix', required=True)
    parser.add_argument('--output-id', required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    seeds = [int(seed) for seed in config['seeds']]
    run_dirs = [
        args.results_root / f'{args.run_prefix}-m2-s{seed}' for seed in seeds
    ]
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip()
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    run_records = [
        {
            'seed': seed,
            'protocol_run': str(directory),
        }
        for seed, directory in zip(seeds, run_dirs)
    ]
    result = write_m3_analysis(
        args.results_root / args.output_id,
        seeds,
        run_dirs,
        config,
        run_records,
        analysis_commit=commit,
        analysis_dirty=dirty,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
