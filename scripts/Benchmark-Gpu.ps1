[CmdletBinding()]
param([switch]$Manual)
if (-not $Manual) { throw 'GPU tuning requires explicit -Manual. Setup and smoke never invoke it.' }
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    . './scripts/Initialize-Gpu.ps1'
    & './.venv/Scripts/python.exe' './scripts/benchmark_gpu.py' --manual
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed; inspect the recorded JSON.' }
} finally { Pop-Location }
