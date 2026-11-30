@echo off
cd /d "%~dp0"
echo SIDETRACK - A1111 16/8 vs RTNVE LINEAR NOISE SCHEDULE 16/8
echo Close any other A1111 or RTNVE render before running.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\25_Run_Sidetrack_Schedule.ps1"
if errorlevel 1 (echo One or more tests failed.) else (echo Both tests complete.)
pause
