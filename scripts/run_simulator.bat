@echo off
setlocal
cd /d "%~dp0.."
python -B -m simulator %*
endlocal
