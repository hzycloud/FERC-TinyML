#!/usr/bin/env bash
set -euo pipefail
output_id="${1:-p6-study}"
seeds="${2:-0,1,2,3,4}"
python -m pytest -q
python -m ferc_tinyml.cli study --config configs/p6.yaml --dataset all --seeds "$seeds" --output-id "$output_id"
