@echo off
cd /d "%~dp0"
echo RTNVE - LANDSCAPE VS PORTRAIT 100F
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\21_Run_Favourite_300_Triplet.ps1" -OrientationDiagnostic
if errorlevel 1 (echo RENDER FAILED. Completed clips retained. See console.) else (echo COMPLETE. See benchmarks\results\orientation_100f_diagnostic)
pause
