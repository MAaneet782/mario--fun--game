@echo off
echo Activating venv...
call .venv\Scripts\activate

echo Installing PyInstaller...
pip install pyinstaller

echo Building Mario Run Fun Game...
REM --add-data syntax on Windows is source;dest
REM We collect all mediapipe dependencies to handle hidden imports
pyinstaller --noconsole --onefile --name "MarioRunFun" --add-data "models;models" --collect-all mediapipe main.py

echo Build complete! The executable is in the 'dist' folder.
pause
