@echo off
setlocal EnableExtensions
REM ==================================================================
REM  Package 24 (step 1) - bolt 4: why did it fail?
REM  Builds the annotation page for the 30 failed bolt 4 segments
REM  (3 cameras, 5 frames per second, the dataset step timeline) and the
REM  dataset reference labels (Align -> misalignment, Twist -> not screwed
REM  on, Approach -> wrong contact). You do NOT need to annotate now:
REM  Claude labels all 30 first, then you check the ones that differ
REM  (run_reason24_check.bat). Rules: docs\package24_bolt4_reason.md
REM  No download, no GPU, no API cost. A few minutes.
REM ==================================================================
title REASSEMBLE_VLM package 24 - bolt 4 failure reasons (prepare)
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

echo.
echo [1/3] Self-test (about 30 seconds) ...
python -m pytest -q tests\test_p24_reason.py tests\test_agreement.py tests\test_annotate.py >"logs\pytest_p24.txt" 2>&1
set "PYTEST_RC=%ERRORLEVEL%"
findstr /R /C:" passed" /C:" failed" /C:" error" "logs\pytest_p24.txt"
if not "%PYTEST_RC%"=="0" goto :tests_failed

echo [2/3] Building the annotation page for the 30 failed bolt 4 segments (a few minutes) ...
python -m scripts.annotate build --part "bolt 4" --annotation-config %ACFG% --task %TASK% --selection data\index\segments.csv --n-fail 30 --n-ok 0 --log "logs\annotate_build_%TASK%.log"
set "BUILD_RC=%ERRORLEVEL%"
if not "%BUILD_RC%"=="0" goto :build_failed

echo [3/3] Dataset reference labels ...
python -m scripts.annotate reference --part "bolt 4" --annotation-config %ACFG% --task %TASK% --log "logs\annotate_reference_%TASK%.log"
if errorlevel 1 goto :ref_failed
echo.
echo ==================================================================
echo   Done. Annotation page: data\derived\annotation\%TASK%\index.html
echo   You do not need to annotate now - tell Claude it is finished.
echo   Claude labels the 30 segments first; then you check the ones
echo   that differ from the dataset with run_reason24_check.bat.
echo ==================================================================
pause
exit /b 0

:build_failed
echo.
echo   [STOP] Building the page failed - see logs\annotate_build_%TASK%.log and tell Claude.
pause
exit /b 2

:ref_failed
echo.
echo   [STOP] Reference labels failed - see logs\annotate_reference_%TASK%.log and tell Claude.
pause
exit /b 2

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
