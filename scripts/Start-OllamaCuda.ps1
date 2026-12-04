[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Initialize-Gpu.ps1')
$root = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$endpoint = [Uri]$env:OLLAMA_HOST
$client = New-Object System.Net.Sockets.TcpClient
try {
    $client.Connect($endpoint.Host, $endpoint.Port)
    throw "Port $($endpoint.Port) is occupied. Stop the existing project server before starting another."
} catch [System.Net.Sockets.SocketException] {
    # Connection refused means the dedicated endpoint is free.
} finally { $client.Dispose() }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $logDir "ollama-$stamp.stdout.log"
$stderr = Join-Path $logDir "ollama-$stamp.stderr.log"
$exe = (Get-Command ollama -ErrorAction Stop).Source
$process = Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$verified = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    if ($process.HasExited) { throw "Ollama exited. Inspect $stderr" }
    $log = Get-Content -LiteralPath $stderr -Raw -ErrorAction SilentlyContinue
    if ($log -match 'inference compute.*library=(ROCm|Vulkan)') {
        Stop-Process -Id $process.Id
        throw "Non-CUDA compute detected. Server stopped; inspect $stderr"
    }
    if ($log -match 'inference compute.*library=CUDA.*RTX 4050') { $verified = $true; break }
}
if (-not $verified) {
    Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
    throw "CUDA discovery could not be verified. Server stopped; inspect $stderr"
}
Write-Host "Verified RTX 4050 CUDA discovery. Server PID: $($process.Id)"
Write-Host "Logs: $stderr"
Write-Host 'Discovery is not model-placement proof. Verify every loaded model using ollama ps.'
