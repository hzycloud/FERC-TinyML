$ErrorActionPreference = 'Stop'
python -m ferc_tinyml.cli data prepare --dataset uci_har --config configs/uci_har.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli smoke --prepared data/prepared/uci_har
exit $LASTEXITCODE
