@echo off
REM Windows one-click start: installs the packages (first run only) and opens the dashboard.
cd /d "%~dp0"
py -m pip install -r requirements.txt --index-url https://pypi.org/simple
py -m streamlit run app.py
pause
