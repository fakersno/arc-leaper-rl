@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src;%CD%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
echo AMP Leaper - W/S move, A/D steer, Shift run, Space leap, R reset, Esc exit
set "POLICY=data\leaper\policies\amp_grip\checkpoints\best_agent.pt"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" play_leaper_live.py --flat-policy --checkpoint "%POLICY%" %*
) else (
    uv run --locked --python 3.12 python play_leaper_live.py --flat-policy --checkpoint "%POLICY%" %*
)
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
