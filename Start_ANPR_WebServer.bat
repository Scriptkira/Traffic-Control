@echo off
title ANPR Guard - Live Web Server
cd /d "%~dp0"
echo Starting ANPR Guard Live Web Server on port 8000...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" server.py --host 0.0.0.0 --port 8000 --open
) else (
    python server.py --host 0.0.0.0 --port 8000 --open
)
pause
