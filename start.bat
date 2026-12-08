@echo off
setlocal
chcp 65001 >nul
title shuli
set "SHULI_PYTHON=%USERPROFILE%\anaconda3\envs\shuli\python.exe"
if not exist "%SHULI_PYTHON%" (
    echo Could not find the shuli Python environment.
    pause
    exit /b 1
)
pushd "%~dp0" || exit /b 1
"%SHULI_PYTHON%" -X utf8 -u "%~dp0bike.py" %* chat
set "SHULI_STATUS=%ERRORLEVEL%"
popd
if not "%SHULI_STATUS%"=="0" pause
exit /b %SHULI_STATUS%
