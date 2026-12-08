#!/usr/bin/env bash
set -euo pipefail
run_id="${1:-p3-uci-s42-repeat}"
python -m pytest -q
python scripts/run_p4_simulation.py --config configs/calibration.yaml --output reports/p4_simulation.json
python -m ferc_tinyml.cli calibrate --method cic_cp --risk 0.10 --delta 0.05 --run-id "$run_id" --config configs/calibration.yaml
python -m ferc_tinyml.cli calibrate --method cic_h --risk 0.10 --delta 0.05 --run-id "$run_id" --config configs/calibration.yaml
python -m ferc_tinyml.cli calibrate --method cic_cp --risk 0.05 --delta 0.05 --run-id "$run_id" --config configs/calibration.yaml
python -m ferc_tinyml.cli calibrate --method cic_h --risk 0.05 --delta 0.05 --run-id "$run_id" --config configs/calibration.yaml
