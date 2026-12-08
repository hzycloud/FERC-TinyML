"""Export a sealed P2 INT8 run into deterministic C arrays."""
import argparse
import json
from pathlib import Path

from ferc_tinyml.firmware_export import export_firmware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--p2-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--golden-count', type=int, default=4)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.golden_count < 1:
        parser.error('--golden-count must be positive')
    if args.output.exists() and not args.force:
        parser.error(f'output already exists, pass --force to replace: {args.output}')
    metadata = export_firmware(args.p2_run, args.output, args.golden_count)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
