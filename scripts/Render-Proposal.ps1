[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv/Scripts/python.exe'
& $python (Join-Path $PSScriptRoot 'build_proposal_pdf.py')
if ($LASTEXITCODE -ne 0) { throw 'Proposal PDF generation failed' }
