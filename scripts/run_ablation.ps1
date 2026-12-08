param(
  [string]$RunId = 'p3-uci-s42-repeat',
  [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli evaluate --variant all --run-id $RunId --config configs/ablation.yaml --seed $Seed
exit $LASTEXITCODE
