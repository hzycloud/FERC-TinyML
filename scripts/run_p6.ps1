param(
  [string]$OutputId = 'p6-study',
  [string]$Seeds = '0,1,2,3,4'
)
$ErrorActionPreference = 'Stop'
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli study --config configs/p6.yaml --dataset all --seeds $Seeds --output-id $OutputId
exit $LASTEXITCODE
