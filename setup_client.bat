@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    python -m venv venv || exit /b 1
)
venv\Scripts\python.exe -m pip install -r requirements-client.txt || exit /b 1
where ffmpeg >nul 2>&1 || winget install --id Gyan.FFmpeg -e
where deno >nul 2>&1 || winget install --id DenoLand.Deno -e
echo Restart your terminal, then run run_gui.bat and configure the Whisper API.
pause
