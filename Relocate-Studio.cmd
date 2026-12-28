@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "TARGET=%USERPROFILE%\Projects\Dhwaj-Studio"
if not "%~1"=="" set "TARGET=%~f1"
pwsh.exe -NoProfile -NonInteractive -File ".\relocate.ps1" -Destination "%TARGET%"
if errorlevel 1 (
    echo Relocation stopped. Your original folder is unchanged.
    if "%~1"=="" pause
    exit /b 1
)
echo Ready at "%TARGET%". Open Start-Studio.cmd there.
if "%~1"=="" pause
