#!/usr/bin/env bash
set -euo pipefail
python -m ferc_tinyml.cli data prepare --dataset uci_har --config configs/uci_har.yaml
python -m pytest -q
python -m ferc_tinyml.cli smoke --prepared data/prepared/uci_har
