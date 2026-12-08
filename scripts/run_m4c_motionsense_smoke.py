"""Train one MotionSense backbone and run the complete M4C protocol."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.experiment import train_experiment
from ferc_tinyml.m2_experiment import run_m2_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path,
                        default=Path('configs/m4c_motionsense.yaml'))
    parser.add_argument('--prepared', type=Path,
                        default=Path('data/prepared/motionsense'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    training = yaml.safe_load(
        Path(config['training_config']).read_text(encoding='utf-8'))
    training['prepared'] = str(args.prepared.resolve())
    training['results'] = str(args.results_root.resolve())
    protocol = yaml.safe_load(
        Path(config['m2_config']).read_text(encoding='utf-8'))
    protocol.update(config['protocol_overrides'])
    protocol['seed'] = args.seed
    p2_id = f'm4c-motionsense-smoke-p2-s{args.seed}'
    m2_id = f'm4c-motionsense-smoke-m2-s{args.seed}'
    train_experiment(training, seed=args.seed, run_id=p2_id)
    result = run_m2_protocol(
        args.results_root.resolve() / p2_id,
        args.prepared,
        args.results_root.resolve() / m2_id,
        protocol,
        m2_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
