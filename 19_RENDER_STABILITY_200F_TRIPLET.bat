@echo off
cd /d "%~dp0"
echo RTNVE - 200 FRAME STABILITY TRIPLET - R-P
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\19_Run_Stability_200_Triplet.ps1"
if errorlevel 1 (echo RENDER FAILED. Completed clips are retained. See console.) else (echo COMPLETE. See benchmarks\results\stability_200f_triplet)
pause
