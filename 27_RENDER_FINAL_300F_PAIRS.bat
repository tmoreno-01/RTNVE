@echo off
cd /d "%~dp0"
title RTNVE - FINAL 300 FRAME RENDERS
echo FINAL RENDER SET - 3 PAIRED PROMPTS, 6 MP4s, 1280x720, 300 FRAMES
echo Close any other A1111 or RTNVE renders before starting.
echo Completed renders are skipped if you restart this launcher.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\27_Run_Final_300F_Pairs.ps1"
if errorlevel 1 (echo One or more renders failed. See suite status and logs.) else (echo All six final renders complete.)
pause
