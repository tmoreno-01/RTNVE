# Run three stability experiments sequentially; keep Windows awake.
param([switch]$RegularOnly)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$script=Join-Path $root "benchmarks\sidetrack_temporal.py"
if (-not (Test-Path $pythonExe -PathType Leaf)) { throw "RTNVE .venv missing." }
if (-not (Test-Path $script -PathType Leaf)) { throw "Global renderer missing; run updater." }
$checkpoint="Z:\ART\AI\2026\AI\SD\STABLE\stable-diffusion-webui\models\Stable-diffusion\cyberrealistic_final.safetensors"
$motion="Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew\extensions\sd-webui-animatediff\model\v3_sd15_mm.ckpt"
if (-not (Test-Path $checkpoint -PathType Leaf)) {
    throw "CyberRealistic checkpoint not found: $checkpoint"
}
if (-not (Test-Path $motion -PathType Leaf)) {
    throw "AnimateDiff V3 motion model not found: $motion"
}
$out=Join-Path $root "benchmarks\results\sidetrack_temporal_100f"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Write-Host "RTNVE: SIDETRACK TEMPORAL BOUNDARY TESTS" -ForegroundColor Cyan
if ($RegularOnly) {
    Write-Host "24D original 16/4 windows with normalized predictions; 24A dense 16/8 control. No irregular windows."
} else {
    Write-Host "24A dense overlap; 24B variable hops; original Sidetrack prompt and seed114."
}
Write-Host "No second pass, LoRAs, masks or upscaling."
Write-Host "Results: $out"
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class RTNVEHighercarPower {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[void][RTNVEHighercarPower]::SetThreadExecutionState([uint32]2147483649)
$argsList=@("--checkpoint",$checkpoint,"--motion",$motion,"--out",$out)
if ($RegularOnly) { $argsList += "--regular-only" }
try {
    & $pythonExe $script @argsList
    if ($LASTEXITCODE -ne 0) { throw "Reference suite reported an error. See console and triplet_manifest.json." }
} finally {
    [void][RTNVEHighercarPower]::SetThreadExecutionState([uint32]2147483648)
}
Write-Host "SUCCESS. Upload MP4s, triplet_manifest.json and pipeline_diagnostic.json." -ForegroundColor Green
