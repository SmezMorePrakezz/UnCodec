@echo off
pushd "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found at "%~dp0venv"
    pause
    popd
    exit /b 1
)
call "venv\Scripts\activate.bat"

set "DATASET_DIR=dataset_multicodec"
set /p "DATASET_DIR=Dataset folder [Enter for 'dataset_multicodec']: "
set "DATASET_DIR=%DATASET_DIR:"=%"
if "%DATASET_DIR%"=="" set "DATASET_DIR=dataset_multicodec"

if not exist "%DATASET_DIR%\train" (
    echo [ERROR] Valid dataset not found at "%DATASET_DIR%\train"
    pause
    popd
    exit /b 1
)

set "EPOCHS=100"
set /p "EPOCHS=Epochs [Enter for 100]: "
if "%EPOCHS%"=="" set "EPOCHS=100"

set "BATCH=4"
set /p "BATCH=Batch size [Enter for 4]: "
if "%BATCH%"=="" set "BATCH=4"

set "GAN_FLAG="
set "USE_GAN=n"
set /p "USE_GAN=Enable GAN discriminator after warmup? (y/n) [Enter for n]: "
if /i "%USE_GAN%"=="y" set "GAN_FLAG=--use-gan --gan-start-epoch 15"

echo.
echo Starting / resuming training...
python train.py --dataset "%DATASET_DIR%" --checkpoints checkpoints --epochs %EPOCHS% --batch-size %BATCH% --workers 4 --prefetch 4 --crops-per-file 8 %GAN_FLAG%

echo.
if errorlevel 1 (
    echo [ERROR] Training stopped with an error.
) else (
    echo [DONE] Training finished.
)
popd
pause