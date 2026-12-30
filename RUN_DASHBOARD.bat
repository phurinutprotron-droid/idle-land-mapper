@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================================
echo   Idle Land Mapper 6.0 - All-Thailand Environmental Research Platform
echo   Multi-Scale Heat Mitigation, Planting AI & Forest Encroachment Watch
echo ============================================================================
echo.

where python >nul 2>&1
if %errorlevel%==0 (
    set PY_CMD=python
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set PY_CMD=py -3
    ) else (
        echo [ERROR] Python 3.10+ not found on this computer.
        echo Please install Python 3.10+ from https://www.python.org/downloads/
        echo (Make sure to check "Add Python to PATH" during installation.)
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating isolated Python virtual environment (.venv)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\streamlit.exe" (
    echo [2/3] Installing required scientific packages from requirements.txt...
    echo       (First-time setup takes ~1-2 minutes depending on internet speed)
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. Check internet connection.
        pause
        exit /b 1
    )
) else (
    echo [OK] Virtual environment and dependencies are already installed.
)

echo.
echo [3/3] Launching Idle Land Mapper 6.0 Dashboard in your default web browser...
echo       (Keep this window open while using the app; press Ctrl+C to stop.)
echo.
".venv\Scripts\streamlit.exe" run app.py
pause
