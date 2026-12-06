@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 23 - bolt 4: judge each step from frames INSIDE the step.
REM    P0 / P25 / P50 / P75 / P100 = 5 wrist frames spread evenly from
REM      the step start to the step end; one classifier per position
REM    E1 = 1 s after the step ends (package 19) - must match it
REM    D  = the step duration only (one number), same cross-validation
REM  Extracts the 5 bolt 4 frames per step, DINOv2 on the GPU, then
REM  the frozen F2S2 recipe for every option. Pre-registered rule in
REM  docs\package23_bolt4_timepoints.md. No download, no API cost.
REM  About 15-30 minutes.
REM ==================================================================
title REASSEMBLE_VLM package 23 - bolt 4 time points
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ENV_NAME=reassemble-vlm"
if not defined HF_HOME set "HF_HOME=%~dp0models\hf"
set "HF_HUB_OFFLINE=1"
set "CONDA_BAT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
  if not defined CONDA_BAT if exist "%%~P\condabin\conda.bat" set "CONDA_BAT=%%~P\condabin\conda.bat"
)
if not defined CONDA_BAT for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%C"
if not defined CONDA_BAT goto :no_conda
call "%CONDA_BAT%" activate %ENV_NAME%
python -c "import os,sys; sys.exit(0 if os.environ.get('CONDA_DEFAULT_ENV')=='%ENV_NAME%' else 1)"
if errorlevel 1 goto :no_env
if not exist "logs" mkdir "logs"

echo.
echo [1/2] Self-test (about 1 minute) ...
python -m pytest -q tests\test_p23_timestep.py >"logs\pytest_p23.txt" 2>&1
set "PYTEST_RC=%ERRORLEVEL%"
findstr /R /C:" passed" /C:" failed" /C:" error" "logs\pytest_p23.txt"
if not "%PYTEST_RC%"=="0" goto :tests_failed

echo [2/2] bolt 4 frames, DINOv2, 5 positions + E1 + duration x 2 questions - the PC will not sleep (about 15-30 minutes) ...
python -m scripts.timestep bolt4 --log "logs\timestep_bolt4.log"
set "RUN_RC=%ERRORLEVEL%"
if "%RUN_RC%"=="3" goto :stopped
if "%RUN_RC%"=="4" goto :check_failed
if "%RUN_RC%"=="2" goto :extract_errors
if not "%RUN_RC%"=="0" goto :failed
echo.
echo ==================================================================
echo   Finished. Report: experiments\p23_bolt4_timepoints\report.md
echo   Tell Claude when done.
echo ==================================================================
if exist "experiments\p23_bolt4_timepoints\report.md" start "" notepad "experiments\p23_bolt4_timepoints\report.md"
pause
exit /b 0

:check_failed
echo.
echo   [STOP] E1 does not match package 19 - the report was written but
echo   do not use it yet. See logs\timestep_bolt4.log and tell Claude.
pause
exit /b 4

:extract_errors
echo.
echo   Finished, but some frames could not be extracted - the report was
echo   still written. See logs\timestep_bolt4.log and tell Claude.
if exist "experiments\p23_bolt4_timepoints\report.md" start "" notepad "experiments\p23_bolt4_timepoints\report.md"
pause
exit /b 2

:stopped
echo.
echo   [STOP] Not scored - see logs\timestep_bolt4.log and tell Claude.
pause
exit /b 3

:failed
echo.
echo   [STOP] A step failed - see logs\timestep_bolt4.log and tell Claude.
pause
exit /b 2

:tests_failed
echo.
echo   [STOP] Self-test failed - see logs\pytest_p23.txt and tell Claude.
pause
exit /b 1

:no_conda
echo conda.bat not found - run setup_windows.bat first.
pause
exit /b 1

:no_env
echo Could not activate the conda env "%ENV_NAME%" - run setup_windows.bat first.
pause
exit /b 1
