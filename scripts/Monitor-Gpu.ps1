[CmdletBinding()]
param([ValidateRange(1, 60)][int]$IntervalSeconds = 2)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Initialize-Gpu.ps1')
$logDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$output = Join-Path $logDir ("gpu-telemetry-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.csv')
Write-Host "Recording $output; press Ctrl+C to stop."
& nvidia-smi "--id=$env:CUDA_VISIBLE_DEVICES" '--query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit' '--format=csv' "--loop=$IntervalSeconds" | Tee-Object -FilePath $output
