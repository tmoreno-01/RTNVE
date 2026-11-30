# Run three stability experiments sequentially; keep Windows awake.
param([switch]$OrientationDiagnostic)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$script=Join-Path $root "benchmarks\favourite_300_triplet.py"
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
$out=Join-Path $root "benchmarks\results\favourite_300f_triplet"
if ($OrientationDiagnostic) { $out=Join-Path $root "benchmarks\results\orientation_100f_diagnostic" }
New-Item -ItemType Directory -Force -Path $out | Out-Null
if ($OrientationDiagnostic) {
    Write-Host "RTNVE: 100-FRAME LANDSCAPE VS PORTRAIT DIAGNOSTIC" -ForegroundColor Cyan
    Write-Host "Identical Highercar prompt and seed 144; only width and height change."
} else {
    Write-Host "RTNVE: THREE 300-FRAME ORIGINAL FAVOURITES" -ForegroundColor Cyan
    Write-Host "21A Highercar new seed; 21B Sidetrack; 21C Walkingthrough. Native 1280x720."
}
Write-Host "CFG5, 20 steps, context16/4, R-P, 10 FPS. Original negative prompt."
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
if ($OrientationDiagnostic) { $argsList += "--orientation-diagnostic" }
try {
    & $pythonExe $script @argsList
    if ($LASTEXITCODE -ne 0) { throw "Reference suite reported an error. See console and triplet_manifest.json." }
} finally {
    [void][RTNVEHighercarPower]::SetThreadExecutionState([uint32]2147483648)
}
Write-Host "SUCCESS. Upload MP4s, triplet_manifest.json and pipeline_diagnostic.json." -ForegroundColor Green
