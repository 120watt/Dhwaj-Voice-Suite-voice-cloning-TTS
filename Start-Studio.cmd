@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Run Setup-Studio.cmd first.
    exit /b 1
)
if not defined DHWAJ_MODELS set "DHWAJ_MODELS=%CD%\models\default"
if not defined TTS_HOME set "TTS_HOME=%CD%\dhwaj-weights"
if not defined HF_HOME set "HF_HOME=%CD%\hf-cache"
set "MPLCONFIGDIR=%CD%\mpl"
set "NUMBA_CACHE_DIR=%CD%\numba-cache"
set "GRADIO_ANALYTICS_ENABLED=False"
set "DHWAJ_START_MODE=%~1"
".venv\Scripts\python.exe" -Bu "webstudio.py"
exit /b %ERRORLEVEL%
