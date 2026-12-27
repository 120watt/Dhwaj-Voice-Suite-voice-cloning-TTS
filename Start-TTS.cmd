@echo off
cd /d "%~dp0.."
set "PYTHONDONTWRITEBYTECODE=1"
set "NUMBA_CACHE_DIR=%CD%\numba-cache"
set "MPLCONFIGDIR=%CD%\mpl"
set "HF_HOME=%CD%\hf-cache"
set "TTS_HOME=%CD%\dhwaj-weights"
set "GRADIO_ANALYTICS_ENABLED=False"
if not exist tts-output mkdir tts-output
cd tts-output
"..\.dh-tts\Scripts\python.exe" "..\Dhwaj-Studio\Dhwaj TTS\app.py"
if errorlevel 1 pause
