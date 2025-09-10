@echo off
echo.
echo ========================================
echo Energy Consumption Optimization Project
echo ========================================
echo.

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Running the project...
python energy_optimization.py

echo.
echo Press any key to exit...
pause >nul

