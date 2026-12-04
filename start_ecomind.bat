@echo off
setlocal
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python and enable Add Python to PATH.
    pause
    exit /b 1
)

echo Starting EcoMind AI. Your browser will open when the server is ready.
echo Keep this window open while using the website. Press Ctrl+C to stop.
python -u server.py
pause
