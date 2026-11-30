@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\24_Run_Sidetrack_Temporal.ps1"
if errorlevel 1 (echo FAILED. See console and results.) else (echo COMPLETE.)
pause
