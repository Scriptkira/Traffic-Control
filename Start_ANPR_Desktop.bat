@echo off
title ANPR Guard - Desktop Software
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" desktop_app.py
) else (
    python desktop_app.py
)
if errorlevel 1 pause
