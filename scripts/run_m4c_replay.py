"""Replay M4C learned terminal risk scores on five existing backbones."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.m4a_experiment import run_m4a_replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/m4c.yaml'))
    parser.add_argument('--prepared', type=Path,
                        default=Path('data/prepared/uci_har'))
    parser.add_argument('--results-root', type=Path, default=Path('results'))
    parser.add_argument('--output-id', required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    protocol = yaml.safe_load(
        Path(config['m2_config']).read_text(encoding='utf-8'))
    protocol.update(config['protocol_overrides'])
    result = run_m4a_replay(
        config,
        args.prepared,
        args.results_root,
        config['backbone_prefix'],
        args.output_id,
        protocol,
        study_label='M4C',
        stage='M4C_UCI_LEARNED_RISK_EXPLORATORY',
        confirmatory_experiment='WISDM_PENDING',
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
