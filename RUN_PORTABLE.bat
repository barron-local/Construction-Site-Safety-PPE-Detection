@echo off
setlocal enabledelayedexpansion
title PPE Detection System (Running via Portable Python)
color 0A

set "SCRIPT_DIR=%~dp0"
set "PORTABLE_PY=%SCRIPT_DIR%python_portable\Scripts\python.exe"

echo ==============================================================================
echo       PPE Detection System - Running via Portable Python Environment
echo ==============================================================================
echo.

if not exist "%PORTABLE_PY%" (
    color 0C
    echo [ERROR] python_portable not found!
    echo Please run CREATE_PORTABLE_ENV.bat first to build the environment.
    echo.
    pause
    exit /b 1
)

echo [*] Checking GPU & Model acceleration...
"%PORTABLE_PY%" -c "import torch; print('[+] PyTorch :', torch.__version__); print('[+] Device  :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (Safe Mode)')"
echo.

echo [*] Starting Production Server (Waitress WSGI)...
echo     Dashboard   : http://localhost:3333/
echo     Kiosk Check : http://localhost:3333/kiosk
echo     Admin Panel : http://localhost:3333/admin
echo.
echo Press Ctrl + C to stop the server anytime.
echo ==============================================================================
echo.

cd /d "%SCRIPT_DIR%Model-Deployment"
"%PORTABLE_PY%" run_production.py

pause
