@echo off
cd /d "%~dp0"
echo RTNVE - FOUR A1111 MATCH DIAGNOSTICS
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\23_Run_A1111_Match_Diagnostic.ps1"
if errorlevel 1 (echo RENDER FAILED. See console.) else (echo COMPLETE. See benchmarks\results\a1111_match_sidetrack_100f_quad)
pause
