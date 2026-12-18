@echo off
setlocal
chcp 65001 >nul
set "APP=%~dp0"
set "PY=%APP%runtime\python.exe"
if not exist "%PY%" set "PY=%APP%.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -B "%APP%predict.py" %*
set "STATUS=%ERRORLEVEL%"
if not defined TELEINSPECT_NOPAUSE pause
exit /b %STATUS%
