@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "TARGET=%USERPROFILE%\Projects\Dhwaj-Studio"
if not "%~1"=="" set "TARGET=%~f1"
".venv\Scripts\python.exe" -B relocate.py "%TARGET%"
if errorlevel 1 (
    echo Relocation stopped. Your original folder is unchanged.
    if "%~1"=="" pause
    exit /b 1
)
echo Ready at "%TARGET%". Open Start-Studio.cmd there.
if "%~1"=="" pause
