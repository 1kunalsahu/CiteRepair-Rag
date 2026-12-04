[CmdletBinding()]
param([switch]$DownloadData, [switch]$DownloadModels)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    if (-not (Test-Path './.venv/Scripts/python.exe')) {
        uv venv --system-site-packages --python 3.12 .venv
        if ($LASTEXITCODE -ne 0) { throw 'uv venv failed' }
    }
    uv pip install --python './.venv/Scripts/python.exe' -e '.[dev]' --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    . './scripts/Initialize-Gpu.ps1'
    & './.venv/Scripts/python.exe' './scripts/verify_cuda.py'
    if ($LASTEXITCODE -ne 0) { throw 'CUDA validation failed; CPU fallback forbidden' }
    if ($DownloadData) { & './.venv/Scripts/python.exe' -m citerepair.cli prepare-data }
    if ($DownloadModels) { & './.venv/Scripts/python.exe' -m citerepair.cli prepare-models }
    Write-Host 'Setup finished. No experiment was launched. Start the dedicated Ollama server separately.'
} finally { Pop-Location }
