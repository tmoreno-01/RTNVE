$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$old="Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew"
$checkpoint="Z:\ART\AI\2026\AI\SD\STABLE\stable-diffusion-webui\models\Stable-diffusion\cyberrealistic_final.safetensors"
$motion=Join-Path $old "extensions\sd-webui-animatediff\model\v3_sd15_mm.ckpt"
$out=Join-Path $root "benchmarks\results\sidetrack_26_1536"
foreach ($path in @($pythonExe,$checkpoint,$motion)) {
    if (-not (Test-Path $path -PathType Leaf)) { throw "Missing required file: $path" }
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class RTNVE26Power {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[void][RTNVE26Power]::SetThreadExecutionState([uint32]2147483649)
$results=@()
try {
    Write-Host "26A: ORIGINAL A1111, 1536x864, SEED 1889, CONTEXT 16 OVERLAP 8" -ForegroundColor Cyan
    & $pythonExe (Join-Path $root "benchmarks\sidetrack_legacy_control.py") --root $old --checkpoint $checkpoint --out (Join-Path $out "26A") --high-resolution
    $code=$LASTEXITCODE
    $results+=@{test="26A";exit_code=$code}
    if ($code -ne 0) { Write-Warning "26A failed; see legacy manifest and console log." }
    Write-Host "26B: RTNVE, 1536x864, SEED 1889, CONTEXT 16 OVERLAP 8, ANIMATEDIFF LINEAR BETAS" -ForegroundColor Cyan
    & $pythonExe (Join-Path $root "benchmarks\sidetrack_temporal.py") --checkpoint $checkpoint --motion $motion --out (Join-Path $out "26B") --high-resolution
    $code=$LASTEXITCODE
    $results+=@{test="26B";exit_code=$code}
    if ($code -ne 0) { Write-Warning "26B failed; see console and manifest." }
} finally {
    [void][RTNVE26Power]::SetThreadExecutionState([uint32]2147483648)
    ConvertTo-Json -InputObject @($results) -Depth 4 | Set-Content -LiteralPath (Join-Path $out "suite_status.json") -Encoding UTF8
}
Write-Host "Results: $out"
if (@($results | Where-Object {$_.exit_code -ne 0}).Count -gt 0) { exit 1 }
Write-Host "Both tests complete. Upload both MP4s and schedule_comparison.json." -ForegroundColor Green
