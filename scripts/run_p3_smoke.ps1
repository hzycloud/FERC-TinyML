param([string]$RunId = 'p2-uci-s42-repeat')
$ErrorActionPreference = 'Stop'
python -m ferc_tinyml.cli audit-eefp --output results/p3-official-clean.json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli fit-router --method eefp --run-id $RunId --config configs/router.yaml --seed 42
exit $LASTEXITCODE
