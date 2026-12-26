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

rem Download the local model the first time (skipped when an Ollama Cloud key is set).
where ollama >nul 2>&1
if errorlevel 1 goto no_ollama
"%VPY%" -c "import config as c, subprocess as s; c.OLLAMA_API_KEY or s.call(['ollama','show',c.OLLAMA_MODEL], stdout=s.DEVNULL, stderr=s.DEVNULL) == 0 or s.call(['ollama','pull',c.OLLAMA_MODEL])"
goto start

:no_ollama
echo [NOTE] Ollama is not installed, so local answers will not work. Get it from https://ollama.com/download

:start
echo App: http://localhost:8501    API docs: http://127.0.0.1:8000/docs
"%VPY%" -m streamlit run app.py --server.address 127.0.0.1
goto end

:failed
echo [ERROR] Setup failed. Check that Python 3.12 (64-bit) is installed and added to PATH.
pause
exit /b 1
:end
pause
