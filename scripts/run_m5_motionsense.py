"""Run five-seed MotionSense confirmation for the frozen M4C method."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.m5_motionsense_experiment import run_m5_motionsense_study


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path,
                        default=Path('configs/m4c_motionsense.yaml'))
    parser.add_argument('--prepared', type=Path,
                        default=Path('data/prepared/motionsense'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--output-id', default='m5-motionsense-five-seed')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    training = yaml.safe_load(
        Path(config['training_config']).read_text(encoding='utf-8'))
    protocol = yaml.safe_load(
        Path(config['m2_config']).read_text(encoding='utf-8'))
    result = run_m5_motionsense_study(
        config,
        args.prepared,
        args.results_root,
        args.output_id,
        training,
        protocol,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
