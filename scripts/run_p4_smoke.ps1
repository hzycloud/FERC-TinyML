param([string]$RunId = 'p3-uci-s42-repeat')
$ErrorActionPreference = 'Stop'
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python scripts/run_p4_simulation.py --config configs/calibration.yaml --output reports/p4_simulation.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli calibrate --method cic_cp --risk 0.10 --delta 0.05 --run-id $RunId --config configs/calibration.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli calibrate --method cic_h --risk 0.10 --delta 0.05 --run-id $RunId --config configs/calibration.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli calibrate --method cic_cp --risk 0.05 --delta 0.05 --run-id $RunId --config configs/calibration.yaml
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli calibrate --method cic_h --risk 0.05 --delta 0.05 --run-id $RunId --config configs/calibration.yaml
exit $LASTEXITCODE
