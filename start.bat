@echo off
REM ============================================================
REM  Art generator launcher
REM  Starts a local web server in this folder and opens the
REM  flow viewer in your browser. Close this window to stop.
REM ============================================================

cd /d "%~dp0"

set PORT=8000
set PAGE=gallery.html

REM -- find a Python launcher (py, then python) --
set PYCMD=
where py >nul 2>nul && set PYCMD=py
if "%PYCMD%"=="" ( where python >nul 2>nul && set PYCMD=python )

if "%PYCMD%"=="" (
  echo.
  echo Python was not found on your system.
  echo Install it from https://www.python.org/downloads/  ^(check "Add to PATH"^),
  echo or run this in the folder instead:  npx serve
  echo.
  pause
  exit /b 1
)

echo Starting local server at http://localhost:%PORT%/
echo Opening %PAGE% ...
echo.
echo Leave this window open while you use the art pages.
echo Press Ctrl+C or close this window to stop the server.
echo.

REM -- open the browser after a short pause so the server is ready --
start "" /b cmd /c "timeout /t 2 >nul & start "" http://localhost:%PORT%/%PAGE%"

REM -- run the server in this window (keeps it alive) --
%PYCMD% -m http.server %PORT%
