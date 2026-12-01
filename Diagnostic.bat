@echo off
setlocal enabledelayedexpansion

echo ======================================================
echo NMR Predictor - Diagnostic Tool
echo ======================================================
echo.
echo Working Directory: %CD%
echo.

echo [1/4] Checking Files...
set MISSING=0
for %%f in (nmr_app.py Start_NMR_App.bat app_icon.png) do (
    if not exist "%%f" (
        echo [ERROR] Missing file: %%f
        set MISSING=1
    ) else (
        echo [OK] Found %%f
    )
)

for %%d in (models codes ketcher dcode portable_python) do (
    if not exist "%%d" (
        echo [ERROR] Missing directory: %%d
        set MISSING=1
    ) else (
        echo [OK] Found directory %%d
    )
)

if %MISSING% EQU 1 (
    echo.
    echo [CRITICAL] Some files are missing! Please reinstall.
) else (
    echo [OK] All core files and directories present.
)

echo.
echo [2/4] Checking Python Environment...
set "PYTHON_PATH=portable_python\WPy64-31180\python-3.11.8.amd64\python.exe"
if not exist "%PYTHON_PATH%" (
    echo [ERROR] Portable Python not found at: %PYTHON_PATH%
    set "PYTHON_PATH=venv\Scripts\python.exe"
    if not exist "!PYTHON_PATH!" (
        echo [ERROR] VENV Python not found either.
        goto :FAILED_PYTHON
    )
)

echo Using Python: %PYTHON_PATH%
"%PYTHON_PATH%" --version
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python execution failed.
    goto :FAILED_PYTHON
)

echo.
echo [3/4] Checking Python Libraries...
"%PYTHON_PATH%" -c "import PyQt5; import rdkit; import torch; import tf_keras; import nfp; print('[OK] Libraries imported successfully')"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Some libraries could not be imported. See error above.
)

echo.
echo [4/4] Attempting to start app in DEBUG mode (Console)...
echo This will show any crash errors. Close the app to finish.
echo.
"%PYTHON_PATH%" nmr_app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] App exited with error code: %ERRORLEVEL%
)

goto :END

:FAILED_PYTHON
echo [ERROR] No working Python environment found.
echo Please ensure the 'portable_python' folder is correctly populated.

:END
echo.
echo Diagnostic finished.
pause
