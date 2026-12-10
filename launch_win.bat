@echo off
rem Start PDF Translator with the environment made by scripts\install.bat
rem (portable Python in .\python, or the virtual environment .\.venv).
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "python\python.exe" (
    set "PY=python\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    echo No Python environment found. Run scripts\install.bat first.
    pause
    exit /b 1
)
"%PY%" launch.py %*
if errorlevel 1 pause
