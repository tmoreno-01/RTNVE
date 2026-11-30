$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$logDir=Join-Path $root "benchmarks\results\sidetrack_combined"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$results=@()
# Separate processes avoid sharing CUDA state; legacy launcher stops its own server.
foreach ($job in @("legacy","regular")) {
    if ($job -eq "legacy") {
        $file=Join-Path $PSScriptRoot "24_Run_Sidetrack_Legacy.ps1"
        $extra=@()
    } else {
        $file=Join-Path $PSScriptRoot "24_Run_Sidetrack_Temporal.ps1"
        $extra=@("-RegularOnly")
    }
    Write-Host "START $job" -ForegroundColor Cyan
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $file @extra
    $code=$LASTEXITCODE
    $results+=@{phase=$job;exit_code=$code;completed=($code -eq 0)}
    ConvertTo-Json -InputObject @($results) -Depth 4 | Set-Content -LiteralPath (Join-Path $logDir "combined_status.json") -Encoding UTF8
    if ($code -ne 0) { Write-Warning "$job failed; continuing to preserve other useful results." }
}
Write-Host "Original engine: benchmarks\results\sidetrack_original_a1111"
Write-Host "Regular context renders: benchmarks\results\sidetrack_temporal_100f"
if (@($results | Where-Object { -not $_.completed }).Count -gt 0) { exit 1 }
