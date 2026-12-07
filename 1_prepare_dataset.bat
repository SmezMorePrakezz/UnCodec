@echo off
pushd "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at "%~dp0venv"
    pause
    popd
    exit /b 1
)
call "venv\Scripts\activate.bat"

:ask_source
set "MUSIC_DIR="
set /p "MUSIC_DIR=Drag ^& drop your lossless music folder (or type path): "
if not defined MUSIC_DIR goto :ask_source
set "MUSIC_DIR=%MUSIC_DIR:"=%"
if "%MUSIC_DIR%"=="" goto :ask_source

if not exist "%MUSIC_DIR%" (
    echo [ERROR] Folder not found: "%MUSIC_DIR%"
    goto :ask_source
)

set "OUT_DIR=dataset_multicodec"
set /p "OUT_DIR=Output dataset folder [Enter for 'dataset_multicodec']: "
set "OUT_DIR=%OUT_DIR:"=%"
if "%OUT_DIR%"=="" set "OUT_DIR=dataset_multicodec"

echo.
echo Focused codecs: yt_aac140   yt_opus251   mp3
set "CODECS=yt_aac140 yt_opus251 mp3"
set /p "CODECS=Space-separated codecs [Enter for all 3]: "
if "%CODECS%"=="" set "CODECS=yt_aac140 yt_opus251 mp3"

echo.
echo Running dataset preparation...
python prepare_dataset.py --source "%MUSIC_DIR%" --out "%OUT_DIR%" --codecs %CODECS%

echo.
if errorlevel 1 (
    echo [ERROR] Dataset preparation failed.
) else (
    echo [DONE] Dataset saved to "%OUT_DIR%".
)
popd
pause