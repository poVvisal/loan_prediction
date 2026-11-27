@echo off
setlocal

set "DEFAULT_NB=loan_approval_model.ipynb"

if "%~1"=="" goto :menu
set "CMD=%~1"
set "FILE=%~2"
if "%FILE%"=="" set "FILE=%DEFAULT_NB%"
goto :dispatch

:menu
set "FILE=%DEFAULT_NB%"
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

:dispatch
if /i "%CMD%"=="clean" (
    jupyter nbconvert --clear-output --inplace "%FILE%"
    goto :done
)
if /i "%CMD%"=="pair" (
    jupytext --set-formats ipynb,py:percent "%FILE%"
    goto :done
)
if /i "%CMD%"=="sync" (
    jupytext --sync "%FILE%"
    goto :done
)
if /i "%CMD%"=="run" (
    jupytext --sync "%FILE%" && jupyter nbconvert --to notebook --execute --inplace "%FILE%"
    goto :done
)
if /i "%CMD%"=="html" (
    jupyter nbconvert --to html "%FILE%"
    goto :done
)
if /i "%CMD%"=="py" (
    jupyter nbconvert --to script "%FILE%"
    goto :done
)

echo Unknown command: %CMD%
echo Usage: .\nb.bat [clean^|pair^|sync^|run^|html^|py] [notebook.ipynb]
if "%~1"=="" pause
exit /b 1

:done
echo.
echo [OK] Finished %CMD% on %FILE%
if "%~1"=="" pause