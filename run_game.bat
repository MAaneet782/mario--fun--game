@echo off
echo Starting Mario Run Fun Game...
if not exist .venv (
    echo Virtual environment not found! Please run the setup first.
    pause
    exit /b
)
call .venv\Scripts\activate
python main.py
pause
