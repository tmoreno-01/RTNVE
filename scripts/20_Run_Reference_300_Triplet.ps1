# Run three stability experiments sequentially; keep Windows awake.
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$script=Join-Path $root "benchmarks\reference_300_triplet.py"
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
$out=Join-Path $root "benchmarks\results\reference_300f_triplet"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Write-Host "RTNVE: THREE 300-FRAME REFERENCE TESTS" -ForegroundColor Cyan
Write-Host "20A medium angle reference; 20B high angle reference; 20C chromatic stability."
Write-Host "Native 1280x720, CFG6, 20 steps, context16, overlap6/4/6, R-P, 10 FPS."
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
try {
    & $pythonExe $script @argsList
    if ($LASTEXITCODE -ne 0) { throw "Reference suite reported an error. See console and triplet_manifest.json." }
} finally {
    [void][RTNVEHighercarPower]::SetThreadExecutionState([uint32]2147483648)
}
Write-Host "SUCCESS. Upload the MP4s and triplet_manifest.json." -ForegroundColor Green
