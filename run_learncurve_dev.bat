@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 21 (development stage) - learning curve for the step
REM  classifiers. Development parts only; bolt 4 is NOT touched here.
REM  In every training fold keep only 25 / 50 / 75 / 100 %% of the
REM  failure examples (all successes kept, test folds unchanged) and see
REM  how much the frozen F2S2 step classifier drops.
REM  Reads the package 19 features from the cache: no new frames, no GPU,
REM  no download, no API cost. Pre-registered rule in
REM  docs\package21_learncurve.md. About 5-15 minutes.
REM ==================================================================
title REASSEMBLE_VLM package 21 - learning curve (development parts)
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
python -m pytest -q tests\test_p21_learncurve.py >"logs\pytest_p21.txt" 2>&1
set "PYTEST_RC=%ERRORLEVEL%"
findstr /R /C:" passed" /C:" failed" /C:" error" "logs\pytest_p21.txt"
if not "%PYTEST_RC%"=="0" goto :tests_failed

echo [2/2] 5 questions x 4 fractions x 10 repeats - the PC will not sleep (about 5-15 minutes) ...
python -m scripts.learncurve dev --log "logs\learncurve_dev.log"
set "RUN_RC=%ERRORLEVEL%"
if "%RUN_RC%"=="3" goto :stopped
if "%RUN_RC%"=="4" goto :check_failed
if not "%RUN_RC%"=="0" goto :failed
echo.
echo ==================================================================
echo   Finished. Report: experiments\p21_learncurve_dev\report.md
echo   Tell Claude when done.
echo ==================================================================
if exist "experiments\p21_learncurve_dev\report.md" start "" notepad "experiments\p21_learncurve_dev\report.md"
pause
exit /b 0

:check_failed
echo.
echo   [STOP] The 100 %% column does not match package 20 - the report was
echo   written but do not use it yet. See logs\learncurve_dev.log and tell Claude.
pause
exit /b 4

:stopped
echo.
echo   [STOP] Not enough data to score - see logs\learncurve_dev.log and tell Claude.
pause
exit /b 3

:failed
echo.
echo   [STOP] A step failed - see logs\learncurve_dev.log and tell Claude.
pause
exit /b 2

:tests_failed
echo.
echo   [STOP] Self-test failed - see logs\pytest_p21.txt and tell Claude.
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
