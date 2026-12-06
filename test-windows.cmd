@echo off
setlocal
cd /d "%~dp0"
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo Install FFmpeg, open a new terminal and try again.
  goto :fail
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 py -3.11 -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Install Python 3.11 or 3.12 with the Python launcher.
  goto :fail
)
".venv\Scripts\python.exe" -m pip install -r requirements-serve.txt
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m demo.local_run
if errorlevel 1 goto :fail
pause
exit /b 0
:fail
pause
exit /b 1
