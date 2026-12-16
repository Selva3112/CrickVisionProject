@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run setup_windows.bat first.
    exit /b 1
)
.venv\Scripts\python.exe scripts\generate_demo.py --output outputs\sample_demo
if errorlevel 1 exit /b 1
echo Open outputs\sample_demo\annotated.mp4 and proximity_trace.png.
