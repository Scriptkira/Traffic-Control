@echo off
title ANPR Guard - Live Public URL (Tunnel)
cd /d "%~dp0"

where cloudflared >nul 2>&1
if errorlevel 1 (
    echo.
    echo [INFO] cloudflared is not installed yet.
    echo Install it once with:
    echo   winget install --id Cloudflare.cloudflared -e
    echo Then re-run this script to publish a live HTTPS link for your client.
    echo.
    pause
    exit /b 1
)

echo Starting ANPR Guard server on 127.0.0.1:8000...
if exist ".venv\Scripts\python.exe" (
    start "ANPR Guard Backend" /min ".venv\Scripts\python.exe" server.py --host 127.0.0.1 --port 8000
) else (
    start "ANPR Guard Backend" /min python server.py --host 127.0.0.1 --port 8000
)

timeout /t 3 /nobreak >nul
echo Opening public HTTPS tunnel (press Ctrl+C to close)...
cloudflared tunnel --url http://127.0.0.1:8000
pause
