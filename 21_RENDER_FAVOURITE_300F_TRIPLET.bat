@echo off
cd /d "%~dp0"
echo RTNVE - THREE ORIGINAL FAVOURITES 300F
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\21_Run_Favourite_300_Triplet.ps1"
if errorlevel 1 (echo RENDER FAILED. Completed clips retained. See console.) else (echo COMPLETE. See benchmarks\results\favourite_300f_triplet)
pause
