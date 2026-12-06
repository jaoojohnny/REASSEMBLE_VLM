@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 22 - bolt 4: give the step classifiers more training
REM  examples from the same videos.
REM    A0 = package 19 (wrist, 1 s after the step ends) - must match it
REM    A1 = also the frames 0 s and 0.5 s after the step ends
REM    A2 = 8 small changes of the 1 s frame (shift, zoom, rotate)
REM    A3 = A1 + A2
REM  Testing always uses the original 1 s frame only; the extra
REM  examples are added to the training folds only.
REM  Extracts the bolt 4 frames at 0 / 0.5 s, DINOv2 on the GPU, then
REM  the frozen F2S2 recipe for every option. Pre-registered rule in
REM  docs\package22_bolt4_aug.md. No download, no API cost.
REM  About 15-30 minutes.
REM ==================================================================
title REASSEMBLE_VLM package 22 - bolt 4 more training examples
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
python -m pytest -q tests\test_p22_augstep.py >"logs\pytest_p22.txt" 2>&1
set "PYTEST_RC=%ERRORLEVEL%"
findstr /R /C:" passed" /C:" failed" /C:" error" "logs\pytest_p22.txt"
if not "%PYTEST_RC%"=="0" goto :tests_failed

echo [2/2] bolt 4 frames, DINOv2, A0-A3 x 2 questions - the PC will not sleep (about 15-30 minutes) ...
python -m scripts.augstep bolt4 --log "logs\augstep_bolt4.log"
set "RUN_RC=%ERRORLEVEL%"
if "%RUN_RC%"=="3" goto :stopped
if "%RUN_RC%"=="4" goto :check_failed
if "%RUN_RC%"=="2" goto :extract_errors
if not "%RUN_RC%"=="0" goto :failed
echo.
echo ==================================================================
echo   Finished. Report: experiments\p22_bolt4_aug\report.md
echo   Tell Claude when done.
echo ==================================================================
if exist "experiments\p22_bolt4_aug\report.md" start "" notepad "experiments\p22_bolt4_aug\report.md"
pause
exit /b 0

:check_failed
echo.
echo   [STOP] A0 does not match package 19 - the report was written but
echo   do not use it yet. See logs\augstep_bolt4.log and tell Claude.
pause
exit /b 4

:extract_errors
echo.
echo   Finished, but some frames could not be extracted - the report was
echo   still written. See logs\augstep_bolt4.log and tell Claude.
if exist "experiments\p22_bolt4_aug\report.md" start "" notepad "experiments\p22_bolt4_aug\report.md"
pause
exit /b 2

:stopped
echo.
echo   [STOP] Not scored - see logs\augstep_bolt4.log and tell Claude.
pause
exit /b 3

:failed
echo.
echo   [STOP] A step failed - see logs\augstep_bolt4.log and tell Claude.
pause
exit /b 2

:tests_failed
echo.
echo   [STOP] Self-test failed - see logs\pytest_p22.txt and tell Claude.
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
