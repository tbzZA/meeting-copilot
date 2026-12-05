@echo off
setlocal
REM Browser panel for Meeting Copilot.
REM Relies on the signed python.exe from this folder's .venv. The official
REM Python installer is Authenticode-signed, so Smart App Control allows it.
REM This script does not launch the unsigned Tauri exe, Rust, or cargo.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" goto missing
if not exist ".venv\Scripts\python.exe" goto missing
call ".venv\Scripts\activate.bat"
REM nvidia-cublas-cu12 and nvidia-cudnn-cu12 9.x DLLs. ctranslate2 searches PATH.
if exist "%~dp0.venv\Lib\site-packages\nvidia\cublas\bin" set "PATH=%~dp0.venv\Lib\site-packages\nvidia\cublas\bin;%PATH%"
if exist "%~dp0.venv\Lib\site-packages\nvidia\cudnn\bin" set "PATH=%~dp0.venv\Lib\site-packages\nvidia\cudnn\bin;%PATH%"
".venv\Scripts\python.exe" -m meeting_copilot --panel --config config.toml
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:missing
echo Missing .venv. Create it in this folder and install the package. See the README.
pause
exit /b 1
