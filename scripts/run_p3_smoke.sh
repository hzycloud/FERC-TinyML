#!/usr/bin/env bash
set -euo pipefail
python -m ferc_tinyml.cli audit-eefp --output results/p3-official-clean.json
python -m pytest -q
python -m ferc_tinyml.cli fit-router --method eefp --run-id "${1:-p2-uci-s42-repeat}" --config configs/router.yaml --seed 42
