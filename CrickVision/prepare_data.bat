@echo off
cd /d "%~dp0"
echo The packaged datasets are ready. To import additional YOLO archives use:
echo .venv\Scripts\python.exe scripts\prepare_dataset.py --sources "your-archive.zip" --out data\imported
