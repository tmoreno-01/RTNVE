# Run three stability experiments sequentially; keep Windows awake.
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$script=Join-Path $root "benchmarks\a1111_match_diagnostic.py"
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
$out=Join-Path $root "benchmarks\results\a1111_match_sidetrack_100f_quad"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Write-Host "RTNVE: FOUR A1111 MATCH DIAGNOSTICS" -ForegroundColor Cyan
Write-Host "23A baseline; 23B midpoint SDE; 23C per-frame seeds; 23D native CLIP emphasis."
Write-Host "Sidetrack original prompt, seed114, CFG5, 100 frames, native 1280x720, 20 steps, 16/4, R-P."
# Only install the two small missing sampler dependencies; never upgrade torch.
& $pythonExe -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(n) is not None for n in ('torchsde', 'trampoline')) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $pythonExe -m pip install --no-deps "torchsde==0.2.6" "trampoline==0.1.2"
    if ($LASTEXITCODE -ne 0) { throw "Sampler dependency installation failed." }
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
try {
    & $pythonExe $script @argsList
    if ($LASTEXITCODE -ne 0) { throw "Diagnostic reported an error. See console and quad_manifest.json." }
} finally {
    [void][RTNVEHighercarPower]::SetThreadExecutionState([uint32]2147483648)
}
Write-Host "SUCCESS. Upload MP4s, quad_manifest.json and pipeline_diagnostic.json." -ForegroundColor Green
