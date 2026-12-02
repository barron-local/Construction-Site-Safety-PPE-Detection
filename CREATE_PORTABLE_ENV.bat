@echo off
setlocal enabledelayedexpansion
title Setup Portable Python Environment (CUDA 12.1)
color 0B

echo ==============================================================================
echo        Setup Portable Python Environment (Self-Contained)
echo ==============================================================================
echo.

set "SCRIPT_DIR=%~dp0"
set "TARGET_DIR=%SCRIPT_DIR%python_portable"

echo Target Directory: "%TARGET_DIR%"
echo.

if exist "%TARGET_DIR%\Scripts\python.exe" (
    echo [+] Found existing python_portable folder.
    goto test_env
)

echo [1/4] Creating virtual environment...
python -m venv "%TARGET_DIR%"
if errorlevel 1 (
    color 0C
    echo [ERROR] Failed to create virtual environment!
    pause
    exit /b 1
)

echo.
echo [2/4] Upgrading pip...
"%TARGET_DIR%\Scripts\python.exe" -m pip install --upgrade pip

echo.
echo [3/4] Installing PyTorch with CUDA 12.1 GPU support...
echo (Downloading around 2.5 - 3 GB, please wait...)
"%TARGET_DIR%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo.
echo [4/4] Installing required libraries from requirements.txt...
"%TARGET_DIR%\Scripts\python.exe" -m pip install -r "%SCRIPT_DIR%requirements.txt"

:test_env
echo.
echo ==============================================================================
echo                     Testing Environment
echo ==============================================================================
"%TARGET_DIR%\Scripts\python.exe" -c "import torch; print('[+] PyTorch Version :', torch.__version__); print('[+] CUDA Available   :', torch.cuda.is_available()); print('[+] Active Device   :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Only')"
echo.

echo ==============================================================================
echo   [SUCCESS] Portable environment is ready!
echo   You can run the app anytime with: RUN_PORTABLE.bat
echo ==============================================================================
echo.
pause
