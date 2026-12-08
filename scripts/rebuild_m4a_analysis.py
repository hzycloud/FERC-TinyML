"""Rebuild M4A analysis from completed exploratory child protocols."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.m4a_experiment import write_m4a_analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/m4a.yaml'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--run-prefix', required=True)
    parser.add_argument('--output-id', required=True)
    parser.add_argument('--study-label', default='M4A')
    parser.add_argument('--stage', default='M4A_UCI_PAIRED_PILOT_REPLAY')
    parser.add_argument('--confirmatory-experiment', default='WISDM_PENDING')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    seeds = [int(seed) for seed in config['seeds']]
    run_directories = [
        args.results_root / f'{args.run_prefix}-m2-s{seed}' for seed in seeds
    ]
    run_records = []
    for seed, directory in zip(seeds, run_directories):
        metrics = json.loads(
            (directory / 'metrics.json').read_text(encoding='utf-8'))
        run_records.append({
            'seed': seed,
            'protocol_run': str(directory),
            'eefp_active': metrics['eefp_active'],
            'corrected_route_source': metrics['corrected_route_source'],
        })
    result = write_m4a_analysis(
        args.results_root / args.output_id,
        seeds,
        run_directories,
        config,
        run_records,
        study_label=args.study_label,
        stage=args.stage,
        confirmatory_experiment=args.confirmatory_experiment,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
