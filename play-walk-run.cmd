@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%CD%;%PYTHONPATH%"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\InstantMimic\.venv\Scripts\python.exe"
if not exist "%PY%" (
    call play-leaper.cmd %*
    exit /b
)
"%PY%" play_leaper_live.py --kind flat %*
if errorlevel 1 pause
