@echo off
cd /d "%~dp0"
set "clip=%~1"
if not defined clip set "clip=inputs\cricket.mp4"
.venv\Scripts\python.exe scripts\run_analysis.py --video "%clip%" --weights models\context.pt --ball-weights models\ball.pt --fpv-weights models\view.json --output outputs\my_run --roi-refine
exit /b %errorlevel%
