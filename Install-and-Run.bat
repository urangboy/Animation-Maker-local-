@echo off
setlocal EnableDelayedExpansion
pushd "%~dp0"
title Anim Maker - Setup & Launcher

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "MODEL_CHECK=%~dp0models\momask\t2m\t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns\model\latest.tar"
set "CLIP_CHECK=%~dp0models\clip\ViT-B-32.pt"

:: Fast offline launch if already installed
if exist "%VENV_PY%" if exist "%MODEL_CHECK%" if exist "%CLIP_CHECK%" (
    echo.
    echo  ======================================================
    echo    Anim Maker is installed and ready ^(100%% offline^).
    echo    Starting local 3D animation studio...
    echo  ======================================================
    echo.
    "%VENV_PY%" -m app.main
    if errorlevel 1 (
        echo.
        echo  Anim Maker exited with an error. Check the message above.
        pause
    )
    popd
    exit /b 0
)

echo.
echo  ==========================================================
echo    ANIM MAKER - One-Click Local Setup (Windows 10 / 11)
echo  ==========================================================
echo.
echo  This setup runs 100%% locally on your PC:
echo   - No login, no cloud, no paid APIs, no subscriptions.
echo   - Works completely offline after this first download.
echo.

:: 1. Detect NVIDIA GPU
set "HAS_GPU=0"
set "GPU_NAME=None (CPU mode)"
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    for /f "delims=" %%G in ('nvidia-smi --query-gpu=name --format=csv,noheader 2^>nul') do (
        set "HAS_GPU=1"
        set "GPU_NAME=%%G"
    )
)

if "%HAS_GPU%"=="1" (
    echo  Detected GPU: !GPU_NAME! ^(CUDA acceleration enabled^)
    echo  Total first-time download size: ~2.9 GB ^(PyTorch CUDA ~2.4 GB + AI Models ~518 MB^)
) else (
    echo  No NVIDIA GPU detected ^(will use CPU mode automatically^)
    echo  Total first-time download size: ~770 MB ^(PyTorch CPU ~250 MB + AI Models ~518 MB^)
)
echo.

if /I "%~1" NEQ "/auto" (
    choice /C YN /M "Start download and setup now?"
    if errorlevel 2 (
        echo Setup cancelled.
        popd
        exit /b 0
    )
)

:: 2. Find Python 3.10 - 3.12 (or install Python 3.11 automatically)
set "SYS_PY="
for %%V in (3.12 3.11 3.10) do (
    if not defined SYS_PY (
        py -%%V --version >nul 2>nul
        if !errorlevel!==0 set "SYS_PY=py -%%V"
    )
)

if not defined SYS_PY (
    where python >nul 2>nul
    if !errorlevel!==0 (
        for /f "tokens=2 delims= " %%P in ('python --version 2^>^&1') do (
            echo %%P | findstr /R "^3\.1[012]\." >nul
            if !errorlevel!==0 set "SYS_PY=python"
        )
    )
)

if not defined SYS_PY (
    echo.
    echo  Python 3.10-3.12 was not found. Installing Python 3.11 automatically...
    set "PY_INSTALLER=%TEMP%\python-3.11.9-amd64.exe"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile '!PY_INSTALLER!'"
    if not exist "!PY_INSTALLER!" (
        echo  Could not download Python automatically. Please install Python 3.11 from python.org and re-run.
        pause
        popd
        exit /b 1
    )
    "!PY_INSTALLER!" /quiet InstallAllUsers=0 PrependPath=1 Include_pip=1 Include_test=0
    del /f /q "!PY_INSTALLER!" >nul 2>nul
    if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
        set "SYS_PY=%LocalAppData%\Programs\Python\Python311\python.exe"
    ) else (
        set "SYS_PY=py -3.11"
    )
)

echo  Using Python: %SYS_PY%
echo.

:: 3. Create virtual environment
if not exist "%VENV_PY%" (
    echo  [1/4] Creating local Python environment ^(.venv^)...
    %SYS_PY% -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo  Failed to create .venv. Please make sure Python 3.10-3.12 is installed cleanly.
        pause
        popd
        exit /b 1
    )
)

echo  [2/4] Updating pip and installing PyTorch...
"%VENV_PY%" -m pip install --upgrade pip --quiet
if "%HAS_GPU%"=="1" (
    "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo  CUDA PyTorch install failed; falling back to CPU PyTorch...
        "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    )
) else (
    "%VENV_PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

echo  [3/4] Installing Anim Maker packages...
"%VENV_PY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo  Package installation failed. Check your internet connection and re-run Install-and-Run.bat.
    pause
    popd
    exit /b 1
)

:: Optional native desktop window wrapper (falls back cleanly to browser if unavailable)
"%VENV_PY%" -m pip install pywebview --quiet >nul 2>nul

echo  [4/4] Downloading MoMask & CLIP AI weights ^(~518 MB total, resume supported^)...
"%VENV_PY%" -m app.main --download-only
if errorlevel 1 (
    echo.
    echo  Model download did not finish. Re-run Install-and-Run.bat anytime to resume!
    pause
    popd
    exit /b 1
)

:: Optional Desktop Shortcut
if /I "%~1" NEQ "/auto" (
    echo.
    choice /C YN /M "Create a Desktop shortcut for Anim Maker?"
    if !errorlevel!==1 (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $sc = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Anim Maker.lnk'); $sc.TargetPath = '%~dp0Install-and-Run.bat'; $sc.WorkingDirectory = '%~dp0'; $sc.Description = 'Anim Maker - Local Text-to-Animation'; $sc.Save()"
        echo  Desktop shortcut created!
    )
)

echo.
echo  Setup complete! Launching Anim Maker...
echo.
"%VENV_PY%" -m app.main
if errorlevel 1 (
    echo.
    echo  Anim Maker stopped with an error.
    pause
)
popd
exit /b 0
