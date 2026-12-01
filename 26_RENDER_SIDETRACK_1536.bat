@echo off
cd /d "%~dp0"
echo SIDETRACK 1536x864 - A1111 16/8 vs RTNVE LINEAR 16/8 - SHARED SEED 1889
echo Close any other A1111 or RTNVE render before running.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\26_Run_Sidetrack_1536.ps1"
if errorlevel 1 (echo One or more tests failed.) else (echo Both tests complete.)
pause
