@echo off
echo ========================================
echo    Ultimate Stable Tracker Launcher
echo ========================================
echo.

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if activation was successful
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    echo Please make sure .venv exists in this directory
    pause
    exit /b 1
)

echo Virtual environment activated successfully!
echo.

REM Run the tracker with GPU acceleration
echo Starting Ultimate Stable Tracker with GPU acceleration...
echo.
echo Controls:
echo   - Press 1-6 to switch between cameras
echo   - Press SPACE to pause/resume
echo   - Press Q to quit
echo   - Press D for debug overlay
echo   - Press S for screenshot
echo.

python app_ultimate.py --device cuda:0 --fp16

REM If the user closes the program, keep window open
echo.
echo Tracker stopped. Press any key to exit...
pause > nul
