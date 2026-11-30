@echo off
cd /d "%~dp0"
echo RTNVE - SIDETRACK MATCH: ORIGINAL ENGINE THEN REGULAR CONTEXT TESTS
echo Close any other A1111 or RTNVE renders before continuing.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\24_Run_Sidetrack_All.ps1"
if errorlevel 1 (
    echo One or more tests failed. See logs and completed results.
) else (
    echo All three tests complete.
)
pause
