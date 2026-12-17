@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%CD%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
where uv >nul 2>&1
if errorlevel 1 (
    echo Missing uv. Install from https://docs.astral.sh/uv/ and reopen this launcher.
    pause
    exit /b 1
)
uv run --locked --python 3.12 python scripts/launch.py %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
