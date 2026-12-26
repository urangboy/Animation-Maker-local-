@echo off
setlocal
pushd "%~dp0"
title Anim Maker - Uninstaller

echo.
echo  ==========================================================
echo    ANIM MAKER - Clean Uninstaller
echo  ==========================================================
echo.
echo  This will remove:
echo   - Desktop shortcut ^(Anim Maker.lnk^)
echo   - Local Python environment ^(.venv^)
echo   - Downloaded AI models ^(models\^)
echo   - Temporary character uploads & caches
echo.
choice /C YN /M "Proceed with removing Anim Maker environment and AI models?"
if errorlevel 2 (
    echo Cancelled.
    popd
    exit /b 0
)

set "DESKTOP_LNK=%USERPROFILE%\Desktop\Anim Maker.lnk"
if exist "%DESKTOP_LNK%" del /f /q "%DESKTOP_LNK%"

if exist "%~dp0.venv" (
    echo Removing .venv...
    rmdir /s /q "%~dp0.venv"
)

if exist "%~dp0models\momask" rmdir /s /q "%~dp0models\momask"
if exist "%~dp0models\clip" rmdir /s /q "%~dp0models\clip"
if exist "%~dp0app\data\uploads" rmdir /s /q "%~dp0app\data\uploads"

choice /C YN /M "Also delete your exported GLB/BVH files in output\ and saved animation library?"
if not errorlevel 2 (
    if exist "%~dp0output" (
        for %%F in ("%~dp0output\*") do if /I not "%%~nxF"==".gitkeep" del /f /q "%%F"
    )
    if exist "%~dp0app\data\library" rmdir /s /q "%~dp0app\data\library"
    if exist "%~dp0app\data\bone_mappings.json" del /f /q "%~dp0app\data\bone_mappings.json"
)

echo.
echo  Cleanup complete! You may now delete this folder if installed from a ZIP.
pause
popd
exit /b 0
