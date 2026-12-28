@echo off
cd /d "%~dp0"
if not exist .venv-lab\Scripts\python.exe py -3.12 -m venv .venv-lab
if errorlevel 1 goto fail
.venv-lab\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Open http://127.0.0.1:5056 after the server starts
.venv-lab\Scripts\python.exe lab.py
:fail
pause
