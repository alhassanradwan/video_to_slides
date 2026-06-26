@echo off
echo ========================================
echo Video2Slides - Starting Application
echo ========================================
echo.

REM Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please create it first with: python -m venv .venv
    echo Then install requirements: .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if activation was successful
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo.
echo Starting Gradio application...
echo The app will open in your browser automatically.
echo Press Ctrl+C to stop the server when done.
echo.

REM Run the app
python app.py

REM If there's an error, pause to see it
if errorlevel 1 (
    echo.
    echo ERROR: Application failed to start!
    pause
)
