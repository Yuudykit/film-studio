@echo off
chcp 65001 >nul
set "PY=%~dp0..\runtime\ComfyUI_windows_portable\python_embeded\python.exe"
if not exist "%PY%" set "PY=python"
start "" "http://127.0.0.1:11438"
"%PY%" "%~dp0studio.py" --serve --port 11438
pause
