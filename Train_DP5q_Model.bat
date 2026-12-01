@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==============================================================
echo [DE] Starte Training des DP5q Quantils-Netzwerks...
echo [EN] Starting Training of DP5q Quantile Network...
echo ==============================================================

:: Python Pfad festlegen
set "PYTHON_EXE=portable_python\WPy64-31180\python-3.11.8.amd64\python.exe"

if not exist "%PYTHON_EXE%" (
    if exist "venv\Scripts\python.exe" (
        set "PYTHON_EXE=venv\Scripts\python.exe"
    ) else (
        echo [ERROR] Keine funktionierende Python-Umgebung gefunden!
        echo Bitte stellen Sie sicher, dass portable_python vorhanden ist.
        pause
        exit /b 1
    )
)

echo [INFO] Verwende Python: %PYTHON_EXE%
echo.

"%PYTHON_EXE%" dcode\train_dp5q_full.py

if !ERRORLEVEL! NEQ 0 (
    echo.
    echo [FEHLER] Das Training wurde mit einem Fehler abgebrochen.
) else (
    echo.
    echo [ERFOLG] DP5q Modell wurde erfolgreich aktualisiert!
)

pause
