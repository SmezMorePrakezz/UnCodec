@echo off
pushd "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment Python not found at "%~dp0venv\Scripts\python.exe"
    pause
    popd
    exit /b 1
)
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

set "CKPT_PATH=models\vorbis-e100.pt"
if not exist "%CKPT_PATH%" (
    echo [ERROR] Checkpoint not found at "%CKPT_PATH%".
    pause
    popd
    exit /b 1
)

:ask_input
echo.
set "INPUT_FILE="
set /p "INPUT_FILE=Drag & drop input audio file (.ogg/.wav/.flac): "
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
echo Restoring "%INPUT_FILE%" using "%CKPT_PATH%"...
"venv\Scripts\python.exe" restore.py --input "%INPUT_FILE%" --output "%OUTPUT_FILE%" --checkpoint "%CKPT_PATH%"

echo.
if errorlevel 1 (
    echo [ERROR] Restoration failed.
) else (
    echo [DONE] Restoration complete.
)
popd
pause