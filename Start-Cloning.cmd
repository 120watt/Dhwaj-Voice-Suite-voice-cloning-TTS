@echo off
cd /d "%~dp0.."
set "PYTHONDONTWRITEBYTECODE=1"
set "NUMBA_CACHE_DIR=%CD%\numba-cache"
set "MPLCONFIGDIR=%CD%\mpl"
".dh-clone\Scripts\python.exe" "Dhwaj-Studio\Dhwaj Voice Cloning\demo_toolbox.py" --models_dir "C:\Users\ASUS\Projects\AI_VOICE_DHWAJ\AI_VOICE_DHWAJ\Dhwaj Voice Cloning\saved_models" --cpu
if errorlevel 1 pause
