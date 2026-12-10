@echo off
rem PDF Translator installer: portable Python in .\python (method A).
rem For a virtual environment made with an installed Python (method B):
rem     install.bat -Method venv
rem Force the PyTorch build: install.bat -Torch cpu   (or cu118, cu128, none)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 %*
pause
