@echo off
setlocal
title AI Personal Tutor - Kaggle GPU and ngrok
cd /d "%~dp0"
set "APP_PYTHON=.venv\Scripts\python.exe"
if exist "%APP_PYTHON%" goto install
py -3.12 -m venv .venv 2>nul
if exist "%APP_PYTHON%" goto install
py -3.11 -m venv .venv 2>nul
if exist "%APP_PYTHON%" goto install
python -c "import sys; assert sys.version_info[:2] in [(3,11),(3,12)]" 2>nul
if errorlevel 1 goto needpython
python -m venv .venv
if errorlevel 1 goto error
:install
if not exist ".venv\tutor-ready" (
    echo Installing the Streamlit client. Kaggle will run the models.
    "%APP_PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    echo ready > ".venv\tutor-ready"
)
echo Choose Kaggle GPU in the sidebar. For setup, open First time setup.
echo Keep this window open while studying. Use Ctrl+C to stop Streamlit.
"%APP_PYTHON%" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto error
exit /b 0
:needpython
echo Install 64-bit Python 3.12 or 3.11 from python.org, then run again.
pause
exit /b 1
:error
echo Check the messages above. See README.md for manual setup.
pause
exit /b 1
