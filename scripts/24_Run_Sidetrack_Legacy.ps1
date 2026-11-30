$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$old="Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew"
$checkpoint="Z:\ART\AI\2026\AI\SD\STABLE\stable-diffusion-webui\models\Stable-diffusion\cyberrealistic_final.safetensors"
$out=Join-Path $root "benchmarks\results\sidetrack_original_a1111"
$script=Join-Path $root "benchmarks\sidetrack_legacy_control.py"
Write-Host "24C: ORIGINAL A1111 LANDSCAPE CONTROL. Close any running A1111 and RTNVE renders first."
& $pythonExe $script --root $old --checkpoint $checkpoint --out $out
if ($LASTEXITCODE -ne 0) { throw "Legacy control failed. See legacy_manifest.json and a1111_console.log." }
Write-Host "COMPLETE: $out" -ForegroundColor Green
