@echo off
REM Double-click this file to start the website.
REM Keep this black window open while you use the website. Close it to stop.
cd /d "%~dp0"
echo Starting the website, please wait about 10 seconds...

REM open the browser after 10 seconds (the time the server needs to start)
start "" cmd /c "timeout /t 10 /nobreak >nul & start http://localhost:8501"

REM start the website with the project's Python (.venv)
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false

REM if we arrive here, the website stopped: the error is written above
pause
