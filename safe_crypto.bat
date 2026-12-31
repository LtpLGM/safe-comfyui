@echo off
chcp 65001 >nul
setlocal

set "ROOT_DIR=%~dp0"
set "VENV_PY=%ROOT_DIR%.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
    set "PY_BIN=%VENV_PY%"
) else (
    set "PY_BIN=python"
)

if "%~1"=="" (
    "%PY_BIN%" "%ROOT_DIR%scripts\safe_crypto.py" interactive
    pause
) else (
    "%PY_BIN%" "%ROOT_DIR%scripts\safe_crypto.py" %*
)
endlocal
