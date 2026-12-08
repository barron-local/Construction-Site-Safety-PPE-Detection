@echo off
title Export TensorRT (.engine FP16) for NVIDIA GPU
echo ============================================================
echo   Exporting YOLO Models to TensorRT (.engine FP16)
echo   Run this ONLY on a PC with NVIDIA GPU + CUDA + TensorRT
echo ============================================================
echo.

cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>nul
if errorlevel 1 (
    echo [ERROR] NVIDIA CUDA GPU not detected on this machine!
    echo TensorRT .engine files can only be built on a PC with an NVIDIA GPU.
    pause
    exit /b 1
)

for %%m in (
    "Model-Deployment\production_models\yolov8s_master_200epochs.pt"
    "Model-Deployment\production_models\yolo11m_custom_sota_colab.pt"
    "Model-Deployment\production_models\yolo11x_ppe_sota_enterprise.pt"
) do (
    if exist %%m (
        echo [+] Exporting %%m ...
        yolo export model=%%m format=engine half=True
        echo.
    )
)

echo ============================================================
echo   Done! Now you can select TensorRT (.engine) in /admin
echo ============================================================
pause
