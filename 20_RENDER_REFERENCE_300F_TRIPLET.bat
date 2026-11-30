@echo off
cd /d "%~dp0"
echo RTNVE - THREE 300-FRAME REFERENCE TESTS - R-P
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\20_Run_Reference_300_Triplet.ps1"
if errorlevel 1 (echo RENDER FAILED. Completed clips retained. See console.) else (echo COMPLETE. See benchmarks\results\reference_300f_triplet)
pause
