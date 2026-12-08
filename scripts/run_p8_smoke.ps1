param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Python) {
    $Python = "python"
}
Push-Location $repoRoot
try {
    & $Python -I scripts/verify_p8.py
    if ($LASTEXITCODE -ne 0) { throw "P8 artifact check failed" }
}
finally {
    Pop-Location
}
