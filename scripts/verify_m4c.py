"""Verify an M4C learned-terminal-risk exploratory replay."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.m4a_verification import verify_m4a_study


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path,
                        default=Path('reports/m4c_acceptance.json'))
    args = parser.parse_args()
    result = verify_m4a_study(
        args.study,
        expected_stage='M4C_UCI_LEARNED_RISK_EXPLORATORY',
        expected_study_label='M4C',
        expected_confirmatory='WISDM_PENDING',
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
