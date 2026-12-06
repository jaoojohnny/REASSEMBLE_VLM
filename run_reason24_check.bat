@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 24 (step 1) - bolt 4 failure reasons: check Claude's labels.
REM  1 collect your exported file from Downloads (adjudication page)
REM  2 refresh the page settings
REM  3 compare Claude with the dataset reference -> the segments to check
REM    -> merge the answer key (gold). Opens the adjudication page while
REM    some segments still need your decision.
REM  On the page: decide each listed segment, click "export JSONL",
REM  then run this file again. Rules: docs\package24_bolt4_reason.md
REM ==================================================================
title REASSEMBLE_VLM package 24 - check bolt 4 failure reasons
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
set "ANN=data\annotations\%TASK%"
echo.
echo [1/3] Collecting exported files (%TASK%__*.jsonl) from Downloads ...
python -m scripts.annotate collect --part "bolt 4" --annotation-config %ACFG% --task %TASK% --log "logs\annotate_collect_%TASK%.log"
echo [2/3] Updating the page settings ...
python -m scripts.annotate refresh --part "bolt 4" --annotation-config %ACFG% --task %TASK% --log "logs\annotate_refresh_%TASK%.log"
echo [3/3] Comparing and merging the answer key ...
python -m scripts.reason24 check --log "logs\reason24_check.log"
set "RC=%ERRORLEVEL%"
if "%RC%"=="3" goto :stopped
if "%RC%"=="5" goto :need_check
if not "%RC%"=="0" goto :failed
echo.
echo ==================================================================
echo   All listed segments are decided. Answer key: %ANN%\gold.jsonl
echo   Summary: %ANN%\reports\check_summary.md - tell Claude.
echo ==================================================================
if exist "%ANN%\reports\check_summary.md" start "" notepad "%ANN%\reports\check_summary.md"
pause
exit /b 0

:need_check
echo.
echo ==================================================================
echo   Some segments need your decision: the adjudication page opens.
echo   A = Claude, B = dataset reference. Decide each listed segment,
echo   click "export JSONL", then run this file again.
echo ==================================================================
if exist "data\derived\annotation\%TASK%\adjudicate.html" start "" "data\derived\annotation\%TASK%\adjudicate.html"
pause
exit /b 0

:stopped
echo.
echo   [STOP] A file is missing - see logs\reason24_check.log and tell Claude.
pause
exit /b 3

:failed
echo.
echo   [STOP] Something failed - see logs\reason24_check.log and tell Claude.
pause
exit /b 2

:no_conda
echo conda.bat not found - run setup_windows.bat first.
pause
exit /b 1

:no_env
echo Could not activate the conda env "%ENV_NAME%" - run setup_windows.bat first.
pause
exit /b 1
