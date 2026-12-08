#!/usr/bin/env bash
set -euo pipefail
run_id="${1:-p3-uci-s42-repeat}"
seed="${2:-42}"
python -m pytest -q
python -m ferc_tinyml.cli evaluate --variant all --run-id "$run_id" --config configs/ablation.yaml --seed "$seed"
