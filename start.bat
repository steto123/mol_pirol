@echo off
echo ==============================================================
echo [EN] Starting NMR Calculator...
echo [DE] Starte NMR Calculator...
echo ==============================================================

:: Check Portable Python first
set "PYTHON_PORTABLE=portable_python\WPy64-31180\python-3.11.8.amd64\python.exe"
if exist "%PYTHON_PORTABLE%" (
    echo [INFO] Using portable Python 3.11...
    "%PYTHON_PORTABLE%" nmr_app.py
    pause
    exit /b
)

:: Fallback to local venv
if not exist venv\Scripts\python.exe (
    echo [EN] Error: No valid Python environment found.
    echo [DE] Fehler: Keine passende Python-Umgebung gefunden.
    pause
    exit /b
)

venv\Scripts\python.exe nmr_app.py

pause
