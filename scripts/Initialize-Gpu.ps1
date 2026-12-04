[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath (Join-Path $PSScriptRoot '../configs/gpu.json') -Raw | ConvertFrom-Json
$devices = @(& nvidia-smi -L)
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed; CUDA setup aborted.' }
$matches4050 = @($devices | Where-Object { $_ -match 'NVIDIA GeForce RTX 4050 Laptop GPU' })
if ($matches4050.Count -ne 1) { throw 'Exactly one RTX 4050 Laptop GPU is required.' }
if ($matches4050[0] -notmatch '\(UUID: (GPU-[^)]+)\)') { throw 'Unable to parse NVIDIA UUID.' }
$env:CUDA_VISIBLE_DEVICES = $Matches[1]
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:OLLAMA_HOST = $config.ollama_host
$env:OLLAMA_VULKAN = 'false'
$env:OLLAMA_IGPU_ENABLE = 'false'
$env:HIP_VISIBLE_DEVICES = '-1'
$env:ROCR_VISIBLE_DEVICES = '-1'
$env:GGML_VK_VISIBLE_DEVICES = '-1'
$env:OLLAMA_NO_CLOUD = 'true'
$env:OLLAMA_FLASH_ATTENTION = 'true'
$env:OLLAMA_KV_CACHE_TYPE = $config.kv_cache_type
$env:OLLAMA_CONTEXT_LENGTH = [string]$config.context_length
$env:OLLAMA_MAX_LOADED_MODELS = [string]$config.max_loaded_models
$env:OLLAMA_NUM_PARALLEL = [string]$config.parallel_requests
$env:OLLAMA_KEEP_ALIVE = '5m'
$env:OLLAMA_DEBUG = '1'
# Do not force a version-specific OLLAMA_LLM_LIBRARY value. CUDA selection
# must be verified in logs; runtime library names change across releases.
Remove-Item Env:OLLAMA_LLM_LIBRARY -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
Write-Host "CUDA device: $env:CUDA_VISIBLE_DEVICES (cuda:0)"
Write-Host "Project Ollama endpoint: $env:OLLAMA_HOST"
Write-Host 'This environment applies to this shell and child processes only.'
