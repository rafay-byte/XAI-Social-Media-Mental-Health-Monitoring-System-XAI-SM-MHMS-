@echo off
title ESMS — Explainable Social Media Monitoring System
echo.
echo  ================================================
echo    ESMS — Mental Health Monitoring System
echo    Starting Flask server on http://127.0.0.1:5000
echo  ================================================
echo.
cd /d "%~dp0..\.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m src.app.app
) else (
    python -m src.app.app
)
pause
