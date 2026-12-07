@echo off
pushd "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at "%~dp0venv"
    pause
    popd
    exit /b 1
)
call "venv\Scripts\activate.bat"

:ask_ckpt
echo.
echo Checkpoint options:
echo   [Enter] = checkpoints\latest.pt
echo   best    = checkpoints\best.pt
echo   Or drag ^& drop / type any full .pt file path
set "CKPT_FILE=checkpoints\latest.pt"
set /p "CKPT_FILE=Checkpoint [Enter for latest.pt]: "
if not defined CKPT_FILE set "CKPT_FILE=checkpoints\latest.pt"
set "CKPT_FILE=%CKPT_FILE:"=%"
if "%CKPT_FILE%"=="" set "CKPT_FILE=checkpoints\latest.pt"
if /i "%CKPT_FILE%"=="best" set "CKPT_FILE=checkpoints\best.pt"
if /i "%CKPT_FILE%"=="best.pt" set "CKPT_FILE=checkpoints\best.pt"
if /i "%CKPT_FILE%"=="latest" set "CKPT_FILE=checkpoints\latest.pt"
if /i "%CKPT_FILE%"=="latest.pt" set "CKPT_FILE=checkpoints\latest.pt"

if not exist "%CKPT_FILE%" (
    echo [ERROR] Checkpoint not found: "%CKPT_FILE%"
    goto :ask_ckpt
)

:ask_input
echo.
set "INPUT_FILE="
set /p "INPUT_FILE=Drag ^& drop input audio file (.webm/.opus/.wav/.flac): "
if not defined INPUT_FILE goto :ask_input
set "INPUT_FILE=%INPUT_FILE:"=%"
if "%INPUT_FILE%"=="" goto :ask_input

if not exist "%INPUT_FILE%" (
    echo [ERROR] File not found: "%INPUT_FILE%"
    goto :ask_input
)

for %%F in ("%INPUT_FILE%") do set "DEFAULT_OUT=%%~dpnF_restored.wav"

set "OUTPUT_FILE="
set /p "OUTPUT_FILE=Output WAV path [Enter for '%DEFAULT_OUT%']: "
if not defined OUTPUT_FILE set "OUTPUT_FILE=%DEFAULT_OUT%"
set "OUTPUT_FILE=%OUTPUT_FILE:"=%"
if "%OUTPUT_FILE%"=="" set "OUTPUT_FILE=%DEFAULT_OUT%"

echo.
echo Checkpoint: "%CKPT_FILE%"
echo Restoring : "%INPUT_FILE%"
python restore.py --input "%INPUT_FILE%" --output "%OUTPUT_FILE%" --checkpoint "%CKPT_FILE%"

echo.
if errorlevel 1 (
    echo [ERROR] Restoration failed.
) else (
    echo [DONE] Restored lossless WAV saved to "%OUTPUT_FILE%".
)
popd
pause