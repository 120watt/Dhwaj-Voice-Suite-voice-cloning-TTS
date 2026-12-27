@echo off
cd /d "%~dp0.."
set "HF_HOME=%CD%\hf-cache"
set "NUMBA_CACHE_DIR=%CD%\numba-cache"
set "MPLCONFIGDIR=%CD%\mpl"
set "TTS_HOME=%CD%\dhwaj-weights"
set "GRADIO_ANALYTICS_ENABLED=False"
if not defined DHWAJ_MODELS set "DHWAJ_MODELS=%USERPROFILE%\Projects\AI_VOICE_DHWAJ\AI_VOICE_DHWAJ\Dhwaj Voice Cloning\saved_models\default"
".dh-tts\Scripts\python.exe" -B "Dhwaj-Studio\studio.py"
if errorlevel 1 pause
