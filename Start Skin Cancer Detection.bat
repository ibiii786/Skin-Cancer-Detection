@echo off
setlocal
title Skin Cancer Detection
cd /d "%~dp0"

set "APPDIR=%~dp0"
if "%APPDIR:~-1%"=="\" set "APPDIR=%APPDIR:~0,-1%"

if not exist "%APPDIR%\manage.py" goto :notextracted
if not exist "%APPDIR%\launcher\start.py" goto :notextracted

rem Python that ships with the project (ZIP package) or a private copy in AppData (GitHub download).
set "PY=%APPDIR%\python311\python.exe"
if exist "%PY%" goto :run
set "PY=%LOCALAPPDATA%\SkinCancerDetection\python311\python.exe"
if exist "%PY%" goto :run

echo.
echo   ==================================================================
echo      SKIN CANCER DETECTION  -  first start, setting things up ...
echo   ==================================================================
echo      Python is not on this computer yet. Downloading a private copy
echo      (it does not change anything else on this computer).
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%APPDIR%\launcher\get-python.ps1" -Dest "%LOCALAPPDATA%\SkinCancerDetection\python311"
if errorlevel 1 goto :nopython
if not exist "%PY%" goto :nopython

:run
"%PY%" -I -u "%APPDIR%\launcher\start.py"
if errorlevel 1 pause
exit /b

:nopython
echo.
echo   ==================================================================
echo    Could not download Python.
echo   ==================================================================
echo    Check that this computer is connected to the internet, then
echo    double-click "Start Skin Cancer Detection.bat" again.
echo.
pause
exit /b 1

:notextracted
echo.
echo   ==================================================================
echo    The program files were not found next to this file.
echo   ==================================================================
echo.
echo    If you opened this from inside the ZIP file:
echo      1. Close this window.
echo      2. Right-click the ZIP file and choose "Extract All...", then "Extract".
echo      3. Open the extracted folder and double-click
echo         "Start Skin Cancer Detection.bat" again.
echo.
pause
exit /b 1
