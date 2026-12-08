"""Export the shared backbone and frozen Q15 EEFP-CIC policy to C arrays."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.complete_firmware import export_complete_policy
from ferc_tinyml.firmware_export import export_firmware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p2-run', type=Path, required=True)
    parser.add_argument('--m2-run', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-id', default='ferc-q15-motionsense-s42')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'output already exists: {args.output}')
    export_firmware(args.p2_run, args.output, golden_count=4)
    result = export_complete_policy(
        args.p2_run,
        args.m2_run,
        args.prepared,
        args.output,
        args.run_id,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
