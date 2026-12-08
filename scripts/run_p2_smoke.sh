#!/usr/bin/env bash
set -euo pipefail
python -m pytest -q
python -m ferc_tinyml.cli train --config configs/experiment.yaml --seed 42
