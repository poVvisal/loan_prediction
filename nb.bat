@echo off
setlocal enabledelayedexpansion

set "DEFAULT_NB=loan_approval_model.ipynb"
set "NON_INTERACTIVE=0"

if not "%~1"=="" (
    set "NON_INTERACTIVE=1"
    set "CMD=%~1"
    set "FILE=%~2"
    if "!FILE!"=="" set "FILE=%DEFAULT_NB%"
    goto :dispatch
)

:menu
set "FILE=%DEFAULT_NB%"
set "CMD="
echo.
echo === NBConvert + Jupytext [%FILE%] ===
echo [1] clean  - Clear outputs (save AI quota)
echo [2] pair   - Pair .ipynb with .py (percent)
echo [3] sync   - Sync edits between .py and .ipynb
echo [4] run    - Sync + Execute notebook in-place
echo [5] html   - Export to HTML report
echo [6] py     - Export to standalone .py script
echo [0] exit
echo.
set /p "CHOICE=Pick one: "
if "%CHOICE%"=="1" set "CMD=clean"
if "%CHOICE%"=="2" set "CMD=pair"
if "%CHOICE%"=="3" set "CMD=sync"
if "%CHOICE%"=="4" set "CMD=run"
if "%CHOICE%"=="5" set "CMD=html"
if "%CHOICE%"=="6" set "CMD=py"
if "%CHOICE%"=="0" exit /b 0
if not defined CMD (
    echo [ERROR] Invalid selection: "%CHOICE%"
    goto :menu
)

:dispatch
if not exist "%FILE%" (
    echo [ERROR] Notebook not found: "%FILE%"
    goto :fail
)

if /i "%CMD%"=="clean" (
    jupyter nbconvert --clear-output --inplace "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

if /i "%CMD%"=="pair" (
    jupytext --set-formats ipynb,py:percent "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

if /i "%CMD%"=="sync" (
    jupytext --sync "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

if /i "%CMD%"=="run" (
    jupytext --sync "%FILE%"
    if errorlevel 1 goto :fail
    jupyter nbconvert --to notebook --execute --inplace "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

if /i "%CMD%"=="html" (
    jupyter nbconvert --to html "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

if /i "%CMD%"=="py" (
    jupyter nbconvert --to script "%FILE%"
    if errorlevel 1 goto :fail
    goto :done
)

echo [ERROR] Unknown command: "%CMD%"
echo Usage: .\nb.bat [clean^|pair^|sync^|run^|html^|py] [notebook.ipynb]
goto :fail

:done
echo.
echo [OK] Finished %CMD% on %FILE%
if "%NON_INTERACTIVE%"=="0" pause
exit /b 0

:fail
echo.
echo [FAILED] Command "%CMD%" on "%FILE%" exited with an error.
if "%NON_INTERACTIVE%"=="0" pause
exit /b 1