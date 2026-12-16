@echo off
setlocal
cd /d "%~dp0"
title RPD Experimental Lab
set "VENV=.venv-lab"
set "VPY=%VENV%\Scripts\python.exe"
if exist "%VPY%" goto dependencies

echo [1/3] Creating Python environment...
where py >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -m venv "%VENV%"
if not errorlevel 1 goto dependencies
py -3 -m venv "%VENV%"
if not errorlevel 1 goto dependencies
:fallback
python -m venv "%VENV%"
if errorlevel 1 goto failed

:dependencies
if not exist "%VPY%" goto failed
echo [2/3] Checking dependencies...
if not exist "%VENV%\requirements-installed.txt" goto install
fc /b "playground\requirements.txt" "%VENV%\requirements-installed.txt" >nul
if errorlevel 1 goto install
"%VPY%" -c "import fastapi, uvicorn, numpy, scipy, sklearn, pandas" >nul 2>nul
if errorlevel 1 goto install
goto launch

:install
"%VPY%" -m pip install -r "playground\requirements.txt"
if errorlevel 1 goto failed
copy /y "playground\requirements.txt" "%VENV%\requirements-installed.txt" >nul
if errorlevel 1 goto failed

:launch
echo [3/3] Starting RPD Experimental Lab...
echo Browser: http://127.0.0.1:8000/lab
echo Press Ctrl+C to stop the server.
"%VPY%" -m playground.launch
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Startup failed. Install Python 3.12 or inspect the error above.
pause
exit /b 1
