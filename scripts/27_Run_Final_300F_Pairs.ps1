$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
Set-Location $root
$pythonExe=Join-Path $root ".venv\Scripts\python.exe"
$old="Z:\ART\AI\2026\AI\SD\NEWTEST\sandboxnew"
$checkpoint="Z:\ART\AI\2026\AI\SD\STABLE\stable-diffusion-webui\models\Stable-diffusion\cyberrealistic_final.safetensors"
$motion=Join-Path $old "extensions\sd-webui-animatediff\model\v3_sd15_mm.ckpt"
$out=Join-Path $root "benchmarks\results\final_300f_pairs_720p"
foreach ($path in @($pythonExe,$checkpoint,$motion)) {
    if (-not (Test-Path $path -PathType Leaf)) { throw "Missing required file: $path" }
}
New-Item -ItemType Directory -Force -Path $out | Out-Null
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class RTNVE27Power {
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@
[void][RTNVE27Power]::SetThreadExecutionState([uint32]2147483649)
$results=@()
function Save-SuiteStatus {
    ConvertTo-Json -InputObject @($results) -Depth 4 | Set-Content -LiteralPath (Join-Path $out "suite_status.json") -Encoding UTF8
}
try {
    & $pythonExe -m py_compile (Join-Path $root "benchmarks\sidetrack_temporal.py") (Join-Path $root "benchmarks\sidetrack_legacy_control.py")
    if ($LASTEXITCODE -ne 0) { throw "Renderer syntax check failed. Run updater again." }
    $seeds=@(114,731,1223)
    $job=0
    for ($pair=1; $pair -le 3; $pair++) {
        $pairId="{0:D2}" -f $pair
        $seed=$seeds[$pair-1]
        foreach ($engine in @("A1111","RTNVE")) {
            $job++
            $name="FINAL_"+$pairId+"_"+$engine
            $jobDir=Join-Path (Join-Path $out ("pair_"+$pairId)) $engine
            if ($engine -eq "A1111") {
                $manifestPath=Join-Path $jobDir "legacy_manifest.json"
                $videoDir=$jobDir
            } else {
                $videoDir=Join-Path $jobDir $name
                $manifestPath=Join-Path $videoDir "completed_results.json"
            }
            $video=Join-Path $videoDir ($name+"_seed"+$seed+"_300f_1280x720.mp4")
            Write-Host "[$job/6] $name | seed $seed | 300 frames | 1280x720 | 16/8" -ForegroundColor Cyan
            $done=$false
            if ((Test-Path $manifestPath -PathType Leaf) -and (Test-Path $video -PathType Leaf)) {
                try {
                    $m=Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
                    $dimensionsOK=if ($engine -eq "A1111") { $m.payload.width -eq 1280 -and $m.payload.height -eq 720 -and $m.payload.seed -eq $seed } else { $m.width -eq 1280 -and $m.height -eq 720 -and $m.seed -eq $seed }
                    $done=($dimensionsOK -and $m.status -eq "complete" -and $m.frames -eq 300 -and $m.name -eq $name -and (Get-Item -LiteralPath $video).Length -gt 1024)
                } catch { $done=$false }
            }
            if ($done) {
                Write-Host "Already complete. Skipping $video" -ForegroundColor Green
                $results+=@{test=$name;exit_code=0;status="skipped_complete";video=$video}
                Save-SuiteStatus
                continue
            }
            if ($engine -eq "A1111") {
                & $pythonExe (Join-Path $root "benchmarks\sidetrack_legacy_control.py") --root $old --checkpoint $checkpoint --out $jobDir --final-pair $pair
            } else {
                & $pythonExe (Join-Path $root "benchmarks\sidetrack_temporal.py") --checkpoint $checkpoint --motion $motion --out $jobDir --final-pair $pair
            }
            $code=$LASTEXITCODE
            if ($code -eq 0 -and -not (Test-Path $video -PathType Leaf)) { $code=1 }
            $results+=@{test=$name;exit_code=$code;status=$(if ($code -eq 0) {"complete"} else {"failed"});video=$video}
            Save-SuiteStatus
            if ($code -ne 0) { Write-Warning "$name failed. See its manifest/log. Continuing to the next render." }
        }
    }
} finally {
    [void][RTNVE27Power]::SetThreadExecutionState([uint32]2147483648)
    Save-SuiteStatus
}
Write-Host "Results: $out"
if (@($results | Where-Object {$_.exit_code -ne 0}).Count -gt 0 -or $results.Count -ne 6) { exit 1 }
Write-Host "All six final MP4s complete." -ForegroundColor Green
