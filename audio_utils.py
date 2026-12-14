import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, correlate, sosfiltfilt


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg not found in PATH. Please install FFmpeg with libopus and libmp3lame."
        )
        
def find_psxavenc() -> Optional[str]:
    """Looks for psxavenc.exe in the project folder, current working dir, or PATH."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "psxavenc.exe",
        script_dir / "psxavenc",
        Path.cwd() / "psxavenc.exe",
        Path.cwd() / "psxavenc",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return shutil.which("psxavenc.exe") or shutil.which("psxavenc")


def lr_to_ms(audio_lr: np.ndarray) -> np.ndarray:
    left = audio_lr[:, 0]
    right = audio_lr[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    return np.stack([mid, side], axis=-1)


def ms_to_lr(audio_ms: np.ndarray) -> np.ndarray:
    mid = audio_ms[:, 0]
    side = audio_ms[:, 1]
    left = mid + side
    right = mid - side
    return np.stack([left, right], axis=-1)


def decode_native_wav(
    input_path: Path,
    output_wav_path: Path,
    ffmpeg_threads: int = 0,
) -> None:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-threads", str(ffmpeg_threads),
        "-i", str(input_path),
        "-ac", "2",
        "-c:a", "pcm_s24le",
        str(output_wav_path),
    ]
    subprocess.run(cmd, check=True)


def resample_soxr_wav(
    input_wav_path: Path,
    output_wav_path: Path,
    target_sr: int,
    cutoff_ratio: float = 0.96,
    ffmpeg_threads: int = 0,
) -> None:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-threads", str(ffmpeg_threads),
        "-i", str(input_wav_path),
        "-ac", "2",
        "-af", f"aresample=resampler=soxr:precision=28:cutoff={cutoff_ratio}:cheby=1:osr={target_sr}",
        "-ar", str(target_sr),
        "-c:a", "pcm_s24le",
        str(output_wav_path),
    ]
    subprocess.run(cmd, check=True)


def detect_effective_cutoff_hz(audio: np.ndarray, sr: int) -> float:
    nyquist = sr / 2.0
    if nyquist <= 12500.0:
        return nyquist

    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n_fft = 4096
    if len(mono) < n_fft:
        return nyquist

    max_start = len(mono) - n_fft
    n_frames = min(240, max(1, len(mono) // n_fft))
    starts = np.linspace(0, max_start, n_frames, dtype=np.int64)
    win = np.hanning(n_fft).astype(np.float32)

    frames = np.stack([mono[s : s + n_fft] for s in starts], axis=0)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-6:
        return nyquist

    active = frames[rms >= 0.08 * peak_rms]
    if len(active) == 0:
        active = frames

    spec = np.abs(np.fft.rfft(active * win[None, :], axis=1))
    psd_p90 = np.percentile(spec ** 2, 90, axis=0)
    psd_db = 10.0 * np.log10(psd_p90 + 1e-18)

    hz_per_bin = sr / float(n_fft)
    smooth_bins = max(3, int(round(250.0 / hz_per_bin)) | 1)
    kernel = np.ones(smooth_bins, dtype=np.float64) / smooth_bins
    psd_smooth = np.convolve(psd_db, kernel, mode="same")

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ref_mask = (freqs >= 1000.0) & (freqs <= 8000.0)
    ref_db = float(np.median(psd_smooth[ref_mask]))

    threshold_db = ref_db - 55.0
    consec_req = max(3, int(round(300.0 / hz_per_bin)))
    valid = psd_smooth >= threshold_db

    consec = 0
    for idx in range(len(freqs) - 1, -1, -1):
        if freqs[idx] < 12000.0:
            break
        if valid[idx]:
            consec += 1
            if consec >= consec_req:
                cutoff_idx = min(len(freqs) - 1, idx + consec_req - 1)
                return float(freqs[cutoff_idx])
        else:
            consec = 0

    return 12000.0


def prepare_fullband_48k_target(
    src_path: Path,
    target_wav_path: Path,
    target_sr: int = 48000,
    min_cutoff_hz: float = 18000.0,
    enable_cutoff_stretch: bool = True,
    ffmpeg_threads: int = 0,
) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        native_wav = tmp_dir / "native.wav"
        decode_native_wav(src_path, native_wav, ffmpeg_threads=ffmpeg_threads)

        audio, native_sr = sf.read(native_wav, dtype="float32", always_2d=True)
        cutoff_hz = detect_effective_cutoff_hz(audio, native_sr)

        if cutoff_hz < min_cutoff_hz:
            return False, f"cutoff={cutoff_hz:.0f}Hz < {min_cutoff_hz:.0f}Hz (likely transcoded)"

        if not enable_cutoff_stretch:
            if native_sr != target_sr:
                resample_soxr_wav(native_wav, target_wav_path, target_sr, ffmpeg_threads=ffmpeg_threads)
            else:
                sf.write(target_wav_path, audio, target_sr, subtype="PCM_24")
            return True, f"sr={native_sr}->{target_sr}(no-stretch), cut={cutoff_hz:.0f}Hz"

        if native_sr >= target_sr and cutoff_hz >= 23200.0:
            if native_sr != target_sr:
                resample_soxr_wav(native_wav, target_wav_path, target_sr, ffmpeg_threads=ffmpeg_threads)
            else:
                sf.write(target_wav_path, audio, target_sr, subtype="PCM_24")
            return True, f"sr={native_sr}->48k(native), cut={cutoff_hz:.0f}Hz"

        crop_sr = int(round(2.0 * cutoff_hz))
        crop_sr = max(int(2 * min_cutoff_hz), min(target_sr, crop_sr))

        if abs(crop_sr - native_sr) <= 300:
            stretched_audio = audio
            actual_crop_sr = native_sr
        else:
            cropped_wav = tmp_dir / "cropped.wav"
            resample_soxr_wav(
                native_wav, cropped_wav, target_sr=crop_sr, cutoff_ratio=0.96, ffmpeg_threads=ffmpeg_threads
            )
            stretched_audio, actual_crop_sr = sf.read(cropped_wav, dtype="float32", always_2d=True)

        target_wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target_wav_path, stretched_audio, target_sr, subtype="PCM_24")
        speed_ratio = target_sr / float(actual_crop_sr)
        return True, f"cut={cutoff_hz:.0f}Hz, {actual_crop_sr}Hz->48k(x{speed_ratio:.3f})"


def _build_codec_encode_args(
    codec_spec: str, seed: Optional[int] = None
) -> Tuple[str, list, str]:
    """
    Focused 3-codec presets:
      - 'yt_aac140'  : YouTube Format 140 (AAC-LC 128k, -cutoff 15500 -> ~15,848 Hz)
      - 'yt_opus251' : YouTube Format 251 (libopus 128k VBR, 48 kHz)
      - 'mp3'        : All-rounder CBR MP3 (random valid 64k-192k, random Joint/L-R stereo,
                       weighted random q 0-9, natural bitrate-dictated cutoff)
    """
    spec = codec_spec.strip().lower()
    
    if spec.startswith("aac_lc:"):
        bitrate = spec.split(":", 1)[1].strip() or "128k"
        if bitrate.isdigit():
            bitrate += "k"
        return "m4a", [
            "-c:a", "aac", "-profile:a", "aac_low",
            "-b:a", bitrate,
            "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
        ], f"aac_lc_{bitrate}"

    if spec == "aac_lc":
        if seed is None:
            return "m4a", [
                "-c:a", "aac", "-profile:a", "aac_low",
                "-b:a", "128k",
                "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
            ], "aac_lc_128k"

        rng = random.Random(seed)
        bitrate_k = rng.randint(32, 192)
        sr_out = rng.choices([44100, 48000], weights=[75, 25], k=1)[0]
        coder = rng.choices(["twoloop", "fast"], weights=[75, 25], k=1)[0]
        ms_mode = rng.choices(["-1", "1", "0"], weights=[70, 15, 15], k=1)[0]
        is_mode = rng.choices(["1", "0"], weights=[80, 20], k=1)[0]
        pns_mode = rng.choices(["1", "0"], weights=[75, 25], k=1)[0]
        tns_mode = rng.choices(["1", "0"], weights=[85, 15], k=1)[0]

        return "m4a", [
            "-c:a", "aac", "-profile:a", "aac_low",
            "-b:a", f"{bitrate_k}k",
            "-aac_coder", coder,
            "-aac_ms", ms_mode,
            "-aac_is", is_mode,
            "-aac_pns", pns_mode,
            "-aac_tns", tns_mode,
            "-ar", str(sr_out),
            "-ac", "2",
            "-movflags", "+faststart",
        ], f"{bitrate_k}k,{sr_out},{coder},ms={ms_mode},is={is_mode},pns={pns_mode},tns={tns_mode}"

    if spec == "yt_opus251":
        return "webm", [
            "-c:a", "libopus", "-b:a", "128k", "-vbr", "on",
            "-compression_level", "10", "-application", "audio",
            "-ar", "48000", "-ac", "2", "-f", "webm",
        ], "opus128k"

    if spec == "yt_aac140":
        if seed is None:
            return "m4a", [
                "-c:a", "aac", "-profile:a", "aac_low",
                "-b:a", "128k", "-cutoff", "15500",
                "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
            ], "aac128k@15.8k"

        rng = random.Random(seed)
        bitrate_k = rng.randint(112, 160)
        cutoff_hz = rng.randint(14000, 17000)
        coder = rng.choices(["twoloop", "fast"], weights=[75, 25], k=1)[0]
        pns = rng.choices(["1", "0"], weights=[75, 25], k=1)[0]

        return "m4a", [
            "-c:a", "aac", "-profile:a", "aac_low",
            "-b:a", f"{bitrate_k}k",
            "-cutoff", str(cutoff_hz),
            "-aac_coder", coder,
            "-aac_pns", pns,
            "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
        ], f"{bitrate_k}k,cut={cutoff_hz},{coder},pns={pns}"

    if spec.startswith("mp3:"):
        parts = [p.strip() for p in spec[4:].split(",")]
        bitrate = parts[0] if len(parts) > 0 and parts[0] else "128k"
        if bitrate.isdigit():
            bitrate += "k"
        mode_str = parts[1] if len(parts) > 1 and parts[1] else "js"
        joint_stereo = 0 if mode_str in ("lr", "normal", "stereo", "0", "n") else 1
        q_val = parts[2] if len(parts) > 2 and parts[2] else "3"

        return "mp3", [
            "-c:a", "libmp3lame",
            "-b:a", bitrate,
            "-abr", "0",
            "-compression_level", str(q_val),
            "-joint_stereo", str(joint_stereo),
            "-ar", "44100",
            "-ac", "2",
        ], f"{bitrate},q={q_val},js={joint_stereo}"
    if spec.startswith("vorbis:"):
        param = spec.split(":", 1)[1].strip() or "q3"
        if param.startswith("q"):
            rate_args = ["-q:a", param[1:]]
            sr_out = 44100
        else:
            if param.isdigit():
                param += "k"
            rate_args = ["-b:a", param]
            br_num = int(param[:-1]) if param[:-1].isdigit() else 128
            sr_out = 32000 if br_num < 48 else 44100
        return "ogg", [
            "-c:a", "libvorbis", *rate_args, "-ar", str(sr_out), "-ac", "2"
        ], f"vorbis_{param}"

    if spec == "vorbis":
        if seed is None:
            return "ogg", [
                "-c:a", "libvorbis", "-q:a", "3", "-ar", "44100", "-ac", "2"
            ], "vorbis_q3"

        rng = random.Random(seed)
        iblock = 0.0 if rng.random() < 0.5 else round(rng.uniform(-15.0, -0.5), 1)

        if rng.random() < 0.6:
            q_val = round(rng.uniform(-1.0, 9.0), 1)
            sr_out = rng.choices([44100, 48000], weights=[75, 25], k=1)[0]
            rate_args = ["-q:a", str(q_val)]
            tag = f"q={q_val}"
        else:
            bitrate_k = rng.randint(32, 320)
            sr_out = 32000 if bitrate_k < 48 else rng.choices([44100, 48000], weights=[75, 25], k=1)[0]
            rate_args = ["-b:a", f"{bitrate_k}k"]
            tag = f"{bitrate_k}k"

        return "ogg", [
            "-c:a", "libvorbis",
            *rate_args,
            "-iblock", str(iblock),
            "-ar", str(sr_out),
            "-ac", "2",
        ], f"{tag},{sr_out},ib={iblock}"

    raise ValueError(
        f"Unsupported codec '{codec_spec}'. "
        "Allowed codecs: yt_aac140, yt_opus251, mp3, aac_lc, vorbis, psx_xa"
    )


def _roundtrip_psx_xa(
    canonical_wav_path: Path,
    decoded_wav_path: Path,
    codec_spec: str,
    target_sr: int = 48000,
    ffmpeg_threads: int = 0,
    seed: Optional[int] = None,
) -> str:
    if ":" in codec_spec:
        xa_sr = int(codec_spec.split(":", 1)[1].strip() or "37800")
    elif seed is None:
        xa_sr = 37800
    else:
        rng = random.Random(seed)
        xa_sr = rng.choices([37800, 18900], weights=[85, 15], k=1)[0]

    psxavenc_bin = find_psxavenc()
    decoded_wav_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        prep_wav = tmp_dir / "prep_xa.wav"

        # Resample cleanly to 37800 Hz or 18900 Hz 16-bit PCM before ADPCM encoding
        prep_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(ffmpeg_threads),
            "-i", str(canonical_wav_path),
            "-ac", "2",
            "-af", f"aresample=resampler=soxr:precision=28:cutoff=0.96:cheby=1:osr={xa_sr}",
            "-ar", str(xa_sr),
            "-c:a", "pcm_s16le",
            str(prep_wav),
        ]
        subprocess.run(prep_cmd, check=True)

        if psxavenc_bin is not None:
            xa_path = tmp_dir / "encoded.xa"
            enc_cmd = [
                psxavenc_bin,
                "-t", "xacd",
                "-f", str(xa_sr),
                "-b", "4",
                "-c", "2",
                str(prep_wav),
                str(xa_path),
            ]
            subprocess.run(enc_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

            dec_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-threads", str(ffmpeg_threads),
                "-f", "psxstr",
                "-i", str(xa_path),
                "-af", f"aresample=resampler=soxr:precision=28:cutoff=0.96:cheby=1:osr={target_sr}",
                "-ar", str(target_sr),
                "-ac", "2",
                "-c:a", "pcm_s24le",
                str(decoded_wav_path),
            ]
            subprocess.run(dec_cmd, check=True)
            return f"psxavenc,{xa_sr}Hz,4bit"

        # Fallback if psxavenc.exe is not found: FFmpeg 4-bit block ADPCM
        rng_fb = random.Random(seed)
        adpcm_codec = rng_fb.choices(["adpcm_ms", "adpcm_ima_wav"], weights=[70, 30], k=1)[0]
        adpcm_wav = tmp_dir / "adpcm_fb.wav"
        enc_fb = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(ffmpeg_threads),
            "-i", str(prep_wav),
            "-c:a", adpcm_codec,
            "-ar", str(xa_sr),
            "-ac", "2",
            str(adpcm_wav),
        ]
        subprocess.run(enc_fb, check=True)

        dec_fb = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(ffmpeg_threads),
            "-i", str(adpcm_wav),
            "-af", f"aresample=resampler=soxr:precision=28:cutoff=0.96:cheby=1:osr={target_sr}",
            "-ar", str(target_sr),
            "-ac", "2",
            "-c:a", "pcm_s24le",
            str(decoded_wav_path),
        ]
        subprocess.run(dec_fb, check=True)
        return f"fallback:{adpcm_codec},{xa_sr}Hz"


def roundtrip_lossy_codec(
    canonical_wav_path: Path,
    decoded_wav_path: Path,
    codec_spec: str,
    target_sr: int = 48000,
    ffmpeg_threads: int = 0,
    seed: Optional[int] = None,
) -> str:
    spec_l = codec_spec.strip().lower()
    if spec_l == "psx_xa" or spec_l.startswith("psx_xa:"):
        return _roundtrip_psx_xa(
            canonical_wav_path,
            decoded_wav_path,
            codec_spec=spec_l,
            target_sr=target_sr,
            ffmpeg_threads=ffmpeg_threads,
            seed=seed,
        )

    decoded_wav_path.parent.mkdir(parents=True, exist_ok=True)
    ext, enc_args, detail = _build_codec_encode_args(codec_spec, seed=seed)

    with tempfile.TemporaryDirectory() as tmpdir:
        encoded_path = Path(tmpdir) / f"encoded.{ext}"

        encode_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(ffmpeg_threads),
            "-i", str(canonical_wav_path),
            *enc_args,
            str(encoded_path),
        ]
        subprocess.run(encode_cmd, check=True)

        decode_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", str(ffmpeg_threads),
            "-i", str(encoded_path),
            "-af", f"aresample=resampler=soxr:precision=28:cutoff=0.96:cheby=1:osr={target_sr}",
            "-ar", str(target_sr),
            "-ac", "2",
            "-c:a", "pcm_s24le",
            str(decoded_wav_path),
        ]
        subprocess.run(decode_cmd, check=True)

    return detail


def _find_transient_lag(
    target_mid: np.ndarray,
    degraded_mid: np.ndarray,
    sample_rate: int,
    max_lag: int,
) -> Tuple[int, float]:
    n_target = len(target_mid)
    win_len = min(n_target, sample_rate * 15)

    if n_target > win_len:
        hop = sample_rate
        best_s = 0
        best_energy = -1.0
        for s in range(0, n_target - win_len + 1, hop):
            e = float(np.sum(target_mid[s : s + win_len] ** 2))
            if e > best_energy:
                best_energy = e
                best_s = s
    else:
        best_s = 0

    ref_seg = target_mid[best_s : best_s + win_len].astype(np.float64)
    d_pad = np.pad(
        degraded_mid.astype(np.float64),
        (max_lag, max_lag + win_len + max(0, n_target - len(degraded_mid))),
        mode="constant",
    )
    search_seg = d_pad[best_s : best_s + win_len + 2 * max_lag]

    if win_len > 256:
        sos = butter(4, [400.0, 12000.0], btype="bandpass", fs=sample_rate, output="sos")
        ref_bp = sosfiltfilt(sos, ref_seg)
        search_bp = sosfiltfilt(sos, search_seg)
    else:
        ref_bp = ref_seg
        search_bp = search_seg

    ref_norm = float(np.sqrt(np.sum(ref_bp ** 2)) + 1e-12)
    corr = correlate(search_bp, ref_bp, mode="valid", method="fft")

    sq = search_bp ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    win_energies = csum[win_len:] - csum[:-win_len]
    denom = ref_norm * np.sqrt(np.maximum(win_energies, 1e-12))

    ncc = corr / denom
    best_k = int(np.argmax(ncc))
    return best_k - max_lag, float(ncc[best_k])


def _apply_sample_shift(degraded: np.ndarray, lag: int, n_target: int) -> np.ndarray:
    if lag > 0:
        shifted = degraded[lag:] if lag < len(degraded) else np.zeros((0, 2), dtype=degraded.dtype)
    elif lag < 0:
        pad_start = np.zeros((-lag, 2), dtype=degraded.dtype)
        shifted = np.concatenate([pad_start, degraded], axis=0)
    else:
        shifted = degraded

    if len(shifted) > n_target:
        aligned = shifted[:n_target]
    elif len(shifted) < n_target:
        pad_end = np.zeros((n_target - len(shifted), 2), dtype=degraded.dtype)
        aligned = np.concatenate([shifted, pad_end], axis=0)
    else:
        aligned = shifted
    return aligned


def verify_sample_alignment(
    target: np.ndarray,
    aligned: np.ndarray,
    sample_rate: int = 48000,
    check_window_samples: int = 32,
) -> Tuple[int, float]:
    t_mid = 0.5 * (target[:, 0] + target[:, 1])
    a_mid = 0.5 * (aligned[:, 0] + aligned[:, 1])
    return _find_transient_lag(t_mid, a_mid, sample_rate, max_lag=check_window_samples)


def sample_align_pair(
    target: np.ndarray,
    degraded: np.ndarray,
    sample_rate: int = 48000,
    max_shift_ms: float = 200.0,
) -> Tuple[np.ndarray, int, float, int]:
    n_target = len(target)
    max_lag = int(round((max_shift_ms / 1000.0) * sample_rate))

    t_mid = 0.5 * (target[:, 0] + target[:, 1])
    d_mid = 0.5 * (degraded[:, 0] + degraded[:, 1])

    lag, _ = _find_transient_lag(t_mid, d_mid, sample_rate, max_lag=max_lag)
    aligned = _apply_sample_shift(degraded, lag, n_target)

    v_lag, v_ncc = verify_sample_alignment(target, aligned, sample_rate=sample_rate, check_window_samples=32)
    if v_lag != 0:
        lag += v_lag
        aligned = _apply_sample_shift(degraded, lag, n_target)
        v_lag, v_ncc = verify_sample_alignment(target, aligned, sample_rate=sample_rate, check_window_samples=32)

    return aligned.astype(np.float32), lag, v_ncc, v_lag