"""Run the approved five-class external comparison on frozen M5 parents."""
import argparse
import json
from pathlib import Path

import yaml

from ferc_tinyml.external_comparison import run_external_comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', type=Path,
        default=Path('configs/external_comparison.yaml'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    output = args.output or Path(config['output'])
    result = run_external_comparison(
        config,
        Path(config['study']),
        Path(config['prepared']),
        output,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
