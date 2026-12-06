@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 24 (step 2) - bolt 4: who can tell WHY it failed?
REM  The 30 failed bolt 4 segments, compared with the answer key (gold):
REM    R0 dataset step -> reason, R1 our step classifier -> reason,
REM    R2 always the most common reason,
REM    V1 Qwen3-VL-8B (local GPU) and V2 GPT (OpenAI API, about US$0.5)
REM    look at 8 frames x 3 cameras and pick the reason.
REM  One prompt version, each model runs once (already-answered
REM  segments are skipped if you run this again).
REM  Rules: docs\package24_bolt4_reason.md. About 20-40 minutes.
REM ==================================================================
title REASSEMBLE_VLM package 24 - bolt 4 failure reasons (models)
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "ENV_NAME=reassemble-vlm"
set "TASK=bolt4_fail30"
set "ACFG=configs\annotation_bolt4.yaml"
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

if not defined HF_HOME set "HF_HOME=%~dp0models\hf"
set "HF_HUB_OFFLINE=1"

echo.
echo [1/4] Self-test (about 30 seconds) ...
python -m pytest -q tests\test_p24_reason.py >"logs\pytest_p24.txt" 2>&1
set "PYTEST_RC=%ERRORLEVEL%"
findstr /R /C:" passed" /C:" failed" /C:" error" "logs\pytest_p24.txt"
if not "%PYTEST_RC%"=="0" goto :tests_failed

echo [2/4] Split + frames for the 30 failed segments (8 x 3 cameras) ...
python -m scripts.reason24 prepare-models --log "logs\reason24_prepare_models.log"
set "PREP_RC=%ERRORLEVEL%"
if "%PREP_RC%"=="3" goto :stopped
if not "%PREP_RC%"=="0" goto :prep_failed

echo [3/4] Qwen3-VL-8B, then GPT - the PC will not sleep (about 20-40 minutes) ...
python -m scripts.run_vlm --experiment configs\experiment_bolt4_reason24.yaml --models configs\model.yaml configs\model_p8.yaml --annotation configs\annotation_bolt4.yaml --log "logs\vlm_reason24.log"
set "VLM_RC=%ERRORLEVEL%"
if not "%VLM_RC%"=="0" echo   NOTE: a model did not run completely - see logs\vlm_reason24.log (the report still lists what ran).

echo [4/4] Scoring ...
python -m scripts.reason24 evaluate --log "logs\reason24_evaluate.log"
set "EV_RC=%ERRORLEVEL%"
if "%EV_RC%"=="3" goto :stopped
echo.
echo ==================================================================
echo   Finished. Report: experiments\p24_bolt4_reason\report.md
if "%EV_RC%"=="4" echo   A model is missing from the report - see logs\vlm_reason24.log.
echo   Tell Claude when done.
echo ==================================================================
if exist "experiments\p24_bolt4_reason\report.md" start "" notepad "experiments\p24_bolt4_reason\report.md"
pause
exit /b 0

:prep_failed
echo.
echo   [STOP] Frames could not be prepared - see logs\reason24_prepare_models.log and tell Claude.
pause
exit /b 2

:stopped
echo.
echo   [STOP] A file is missing - see the logs\reason24_*.log files and tell Claude.
pause
exit /b 3

:tests_failed
echo.
echo   [STOP] Self-test failed - see logs\pytest_p24.txt and tell Claude.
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
