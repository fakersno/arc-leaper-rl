@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
if exist "..\InstantMimic\.venv\Scripts\python.exe" goto ready
uv run --no-sync python play_leaper_live.py --kind flat --tripod-demo fl %*
exit /b
:ready
call play-walk-run.cmd --tripod-demo fl %*
