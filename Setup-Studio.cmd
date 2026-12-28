@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where uv >nul 2>&1 || (echo Install uv first. & exit /b 1)
if not defined DHWAJ_PYTHON set "DHWAJ_PYTHON=3.10.20"
if not exist ".venv\Scripts\python.exe" (
    uv venv --python "%DHWAJ_PYTHON%" .venv || exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3,10))" || (echo Expected Python 3.10 in .venv. & exit /b 1)
uv pip install --python ".venv\Scripts\python.exe" -r studio.lock.txt || exit /b 1
uv pip check --python ".venv\Scripts\python.exe" || exit /b 1
".venv\Scripts\python.exe" -B setup_models.py --allow-missing
exit /b %ERRORLEVEL%
