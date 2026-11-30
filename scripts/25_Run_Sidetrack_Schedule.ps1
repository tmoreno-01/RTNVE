$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$old="Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew"
$checkpoint="Z:\ART\AI\2026\AI\SD\STABLE\stable-diffusion-webui\models\Stable-diffusion\cyberrealistic_final.safetensors"
$motion=Join-Path $old "extensions\sd-webui-animatediff\model\v3_sd15_mm.ckpt"
$out=Join-Path $root "benchmarks\results\sidetrack_25_schedule_match"
foreach ($path in @($pythonExe,$checkpoint,$motion)) {
    if (-not (Test-Path $path -PathType Leaf)) { throw "Missing required file: $path" }
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class RTNVE25Power {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[void][RTNVE25Power]::SetThreadExecutionState([uint32]2147483649)
$results=@()
try {
    Write-Host "25A: ORIGINAL A1111, CONTEXT 16 OVERLAP 8" -ForegroundColor Cyan
    & $pythonExe (Join-Path $root "benchmarks\sidetrack_legacy_control.py") --root $old --checkpoint $checkpoint --out (Join-Path $out "25A") --dense-overlap
    $code=$LASTEXITCODE
    $results+=@{test="25A";exit_code=$code}
    if ($code -ne 0) { Write-Warning "25A failed; see legacy manifest and console log." }
    Write-Host "25B: RTNVE, CONTEXT 16 OVERLAP 8, ANIMATEDIFF LINEAR BETAS" -ForegroundColor Cyan
    & $pythonExe (Join-Path $root "benchmarks\sidetrack_temporal.py") --checkpoint $checkpoint --motion $motion --out (Join-Path $out "25B") --linear-schedule
    $code=$LASTEXITCODE
    $results+=@{test="25B";exit_code=$code}
    if ($code -ne 0) { Write-Warning "25B failed; see console and manifest." }
} finally {
    [void][RTNVE25Power]::SetThreadExecutionState([uint32]2147483648)
    ConvertTo-Json -InputObject @($results) -Depth 4 | Set-Content -LiteralPath (Join-Path $out "suite_status.json") -Encoding UTF8
}
Write-Host "Results: $out"
if (@($results | Where-Object {$_.exit_code -ne 0}).Count -gt 0) { exit 1 }
Write-Host "Both tests complete. Upload both MP4s and schedule_comparison.json." -ForegroundColor Green
