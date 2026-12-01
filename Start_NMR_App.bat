@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo Starting NMR 13C Predictor...

:: Check if nmr_app.py exists
if not exist "nmr_app.py" (
    echo [ERROR] nmr_app.py not found in current directory: %CD%
    pause
    exit /b 1
)

:: Try Local VENV first
set "PYTHON_VENV=venv\Scripts\pythonw.exe"
if exist "%PYTHON_VENV%" (
    echo [INFO] Using local venv...
    start "" "%PYTHON_VENV%" "nmr_app.py"
    if !ERRORLEVEL! EQU 0 exit /b
)

:: Try Portable Python
set "PYTHON_PORTABLE=portable_python\WPy64-31180\python-3.11.8.amd64\pythonw.exe"
if exist "%PYTHON_PORTABLE%" (
    echo [INFO] Using portable python...
    start "" "%PYTHON_PORTABLE%" "nmr_app.py"
    if !ERRORLEVEL! EQU 0 exit /b
)

:: If we are here, both failed or weren't found
echo.
echo [ERROR] No working Python environment found!
echo.
echo Checked paths:
echo 1. %PYTHON_VENV%
echo 2. %PYTHON_PORTABLE%
echo.
echo Please run 'Diagnostic.bat' to troubleshoot the issue.
pause
