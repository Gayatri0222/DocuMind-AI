@echo off
cd /d "%~dp0"
title DocuMind AI

if exist ".venv\Scripts\python.exe" goto install
echo Creating virtual environment...
py -3.12 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 goto failed

:install
set "VPY=.venv\Scripts\python.exe"
echo Checking packages. The first time takes several minutes...
"%VPY%" -m pip install -q -r requirements.txt
if errorlevel 1 goto failed

echo App: http://localhost:8501    API docs: http://127.0.0.1:8000/docs
"%VPY%" -m streamlit run app.py --server.address 127.0.0.1
goto end

:failed
echo [ERROR] Setup failed. Check that Python 3.12 (64-bit) is installed and added to PATH.
pause
exit /b 1
:end
pause
