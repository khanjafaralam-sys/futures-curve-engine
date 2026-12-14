@echo off
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
%PY% -m fce.data && %PY% scripts\run_research.py && %PY% scripts\build_dashboard.py
pause
