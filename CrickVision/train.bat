@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe exit /b 1
.venv\Scripts\python.exe scripts\train_yolo.py --data data\context\data.yaml --name context --device cpu --epochs 20 --batch 4
exit /b %errorlevel%
