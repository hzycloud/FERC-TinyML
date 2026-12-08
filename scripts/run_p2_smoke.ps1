$ErrorActionPreference = 'Stop'
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m ferc_tinyml.cli train --config configs/experiment.yaml --seed 42
exit $LASTEXITCODE
