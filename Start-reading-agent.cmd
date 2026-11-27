@echo off
setlocal
cd /d "%~dp0"
set "CET_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "CET_PYTHON=%~dp0.venv\Scripts\python.exe"
echo Reading Agent: http://127.0.0.1:8765
if exist "annotations\releases\current.json" (
  "%CET_PYTHON%" -B -X utf8 -m cet_reading serve %*
) else (
  if not exist "run-demo\model\manifest.json" (
    "%CET_PYTHON%" -B -X utf8 -m cet_reading.demo --output run-demo
    if errorlevel 1 goto failed
  )
  "%CET_PYTHON%" -B -X utf8 -m cet_reading serve --demo --model-dir run-demo/model %*
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or startup failed. Follow README.md for dependencies and frontend build.
pause
exit /b 1
