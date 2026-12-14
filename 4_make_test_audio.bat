@echo off
pushd "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment Python not found at "%~dp0venv\Scripts\python.exe"
    pause
    popd
    exit /b 1
)
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

:ask_input
set "INPUT_FILE="
set /p "INPUT_FILE=Drag & drop lossless audio file to create test pair: "
if not defined INPUT_FILE goto :ask_input
set "INPUT_FILE=%INPUT_FILE:"=%"
if "%INPUT_FILE%"=="" goto :ask_input

if not exist "%INPUT_FILE%" (
    echo [ERROR] File not found: "%INPUT_FILE%"
    goto :ask_input
)

echo.
echo Codec options: yt_opus251, yt_aac140, mp3, aac_lc, vorbis, psx_xa
set "CODEC=yt_opus251"
set /p "CODEC=Codec preset [Enter for 'yt_opus251']: "
if "%CODEC%"=="" set "CODEC=yt_opus251"

if /i "%CODEC%"=="mp3" goto :ask_mp3_opts
if /i "%CODEC%"=="aac_lc" goto :ask_aac_opts
if /i "%CODEC%"=="vorbis" goto :ask_vorbis_opts
if /i "%CODEC%"=="psx_xa" goto :ask_xa_opts
goto :build_tags

:ask_mp3_opts
echo.
set "MP3_BR=128k"
set /p "MP3_BR=MP3 CBR bitrate (e.g. 64k, 96k, 128k, 160k, 192k, 320k) [Enter for 128k]: "
if "%MP3_BR%"=="" set "MP3_BR=128k"
if /i not "%MP3_BR:~-1%"=="k" set "MP3_BR=%MP3_BR%k"

set "MP3_MODE_IN=j"
set /p "MP3_MODE_IN=Stereo mode - [j]oint stereo or [n]ormal L/R stereo [Enter for joint]: "
if "%MP3_MODE_IN%"=="" set "MP3_MODE_IN=j"
set "MP3_MODE=js"
if /i "%MP3_MODE_IN%"=="n" set "MP3_MODE=lr"
if /i "%MP3_MODE_IN%"=="lr" set "MP3_MODE=lr"
if /i "%MP3_MODE_IN%"=="normal" set "MP3_MODE=lr"
if /i "%MP3_MODE_IN%"=="stereo" set "MP3_MODE=lr"
if /i "%MP3_MODE_IN%"=="0" set "MP3_MODE=lr"

set "MP3_Q=3"
set /p "MP3_Q=LAME q value (0=best, 3=typical, 9=fastest) [Enter for 3]: "
if "%MP3_Q%"=="" set "MP3_Q=3"

set "CODEC=mp3:%MP3_BR%,%MP3_MODE%,%MP3_Q%"
set "CODEC_TAG=mp3_%MP3_BR%_%MP3_MODE%_q%MP3_Q%"
goto :paths_ready

:ask_aac_opts
echo.
set "AAC_BR=128k"
set /p "AAC_BR=AAC-LC bitrate (32k - 192k) [Enter for 128k]: "
if "%AAC_BR%"=="" set "AAC_BR=128k"
if /i not "%AAC_BR:~-1%"=="k" set "AAC_BR=%AAC_BR%k"

set "CODEC=aac_lc:%AAC_BR%"
set "CODEC_TAG=aac_lc_%AAC_BR%"
goto :paths_ready

:ask_vorbis_opts
echo.
set "VORB_VAL=q3"
set /p "VORB_VAL=Vorbis quality (e.g. q-1 to q9) or bitrate (32k - 320k) [Enter for q3]: "
if "%VORB_VAL%"=="" set "VORB_VAL=q3"

set "CODEC=vorbis:%VORB_VAL%"
set "CODEC_TAG=vorbis_%VORB_VAL%"
goto :paths_ready

:ask_xa_opts
echo.
set "XA_SR=37800"
set /p "XA_SR=PS1 CD-XA sample rate (37800 or 18900) [Enter for 37800]: "
if "%XA_SR%"=="" set "XA_SR=37800"

set "CODEC=psx_xa:%XA_SR%"
set "CODEC_TAG=psx_xa_%XA_SR%"
goto :paths_ready

:build_tags
set "CODEC_TAG=%CODEC::=_%"
set "CODEC_TAG=%CODEC_TAG:@=_%"
set "CODEC_TAG=%CODEC_TAG:,=_%"

:paths_ready
for %%F in ("%INPUT_FILE%") do (
    set "REF_WAV=%%~dpnF_1_ref_48k.wav"
    set "DEG_WAV=%%~dpnF_2_%CODEC_TAG%_48k.wav"
)

set "TEST_IN=%INPUT_FILE%"
set "TEST_REF=%REF_WAV%"
set "TEST_DEG=%DEG_WAV%"
set "TEST_CODEC=%CODEC%"

echo.
echo Creating 48kHz reference and %CODEC% degraded test WAV...
"venv\Scripts\python.exe" -c "import os, shutil, tempfile; from pathlib import Path; import soundfile as sf; from audio_utils import check_ffmpeg, decode_native_wav, resample_soxr_wav, roundtrip_lossy_codec, sample_align_pair; check_ffmpeg(); inp, ref, deg, codec = Path(os.environ['TEST_IN']), Path(os.environ['TEST_REF']), Path(os.environ['TEST_DEG']), os.environ['TEST_CODEC']; tmp = Path(tempfile.mkdtemp()); nat = tmp / 'nat.wav'; raw = tmp / 'raw.wav'; decode_native_wav(inp, nat); a, sr = sf.read(nat, dtype='float32', always_2d=True); (sf.write(ref, a, 48000, subtype='PCM_24') if sr == 48000 else resample_soxr_wav(nat, ref, 48000, cutoff_ratio=0.96)); roundtrip_lossy_codec(ref, raw, codec, target_sr=48000); t, _ = sf.read(ref, dtype='float32', always_2d=True); d, _ = sf.read(raw, dtype='float32', always_2d=True); al, lag, ncc, v_lag = sample_align_pair(t, d, 48000); sf.write(deg, al, 48000, subtype='PCM_24'); shutil.rmtree(tmp, ignore_errors=True); print(f'Aligned lag={lag:+d}, verify_lag={v_lag}, sync_corr={ncc:.5f}')"

echo.
if errorlevel 1 (
    echo [ERROR] Failed to create test audio files.
) else (
    echo [DONE] Created:
    echo   1. "%REF_WAV%"
    echo   2. "%DEG_WAV%"
)
popd
pause