import argparse
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import soundfile as sf
from tqdm import tqdm

from audio_utils import (
    check_ffmpeg,
    find_psxavenc,
    prepare_fullband_48k_target,
    roundtrip_lossy_codec,
    sample_align_pair,
    verify_sample_alignment,
)
from config import AudioConfig

LOSSLESS_EXTS = {".wav", ".flac", ".aiff", ".aif", ".wv"}
ALLOWED_CODECS = {"yt_aac140", "yt_opus251", "mp3", "aac_lc", "vorbis", "psx_xa"}


def _sanitize_tag(codec_spec: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", codec_spec.strip().lower())


def _process_one_file(
    task: Tuple[int, Path, Path, str, AudioConfig, List[str], float, float, bool, int]
) -> str:
    (
        idx, src_path, output_dir, split, cfg, codecs,
        min_corr, min_cutoff_hz, enable_stretch, ff_threads
    ) = task
    stem = f"{idx:05d}_{src_path.stem}".replace("__", "_")
    target_wav = output_dir / split / "target" / f"{stem}.wav"

    try:
        ok, prep_msg = prepare_fullband_48k_target(
            src_path,
            target_wav,
            target_sr=cfg.sample_rate,
            min_cutoff_hz=min_cutoff_hz,
            enable_cutoff_stretch=enable_stretch,
            ffmpeg_threads=ff_threads,
        )
        if not ok:
            target_wav.unlink(missing_ok=True)
            return f"[WARN] Skipped {src_path.name}: {prep_msg}"

        target_audio, sr_t = sf.read(target_wav, dtype="float32", always_2d=True)
        if sr_t != cfg.sample_rate:
            raise RuntimeError(f"Target sample rate mismatch ({sr_t})")

        logs = []
        kept_any = False

        for c_idx, codec_spec in enumerate(codecs):
            tag = _sanitize_tag(codec_spec)
            deg_wav = output_dir / split / "degraded" / f"{stem}__{tag}.wav"
            temp_decoded = output_dir / split / "degraded" / f"{stem}__{tag}_raw.wav"

            detail = roundtrip_lossy_codec(
                target_wav,
                temp_decoded,
                codec_spec=codec_spec,
                target_sr=cfg.sample_rate,
                ffmpeg_threads=ff_threads,
                seed=42 + idx * 10 + c_idx,
            )

            degraded_audio, sr_d = sf.read(temp_decoded, dtype="float32", always_2d=True)
            temp_decoded.unlink(missing_ok=True)
            if sr_d != cfg.sample_rate:
                raise RuntimeError(f"Decoded sample rate mismatch ({sr_d})")

            aligned_deg, lag, ncc, v_lag = sample_align_pair(
                target_audio,
                degraded_audio,
                sample_rate=cfg.sample_rate,
                max_shift_ms=cfg.max_align_shift_ms,
            )

            if v_lag != 0 or ncc < min_corr or len(aligned_deg) != len(target_audio):
                logs.append(f"{tag}:SKIP(v_lag={v_lag},ncc={ncc:.3f})")
                continue

            sf.write(deg_wav, aligned_deg, cfg.sample_rate, subtype="PCM_24")
            kept_any = True
            logs.append(f"{tag}({detail}):lag={lag:+d},ncc={ncc:.4f}")

        if not kept_any:
            target_wav.unlink(missing_ok=True)
            return f"[WARN] Skipped {src_path.name}: all codecs failed alignment"

        return f"[{split}] {src_path.name} ({prep_msg}) -> " + " | ".join(logs)
    except Exception as e:
        target_wav.unlink(missing_ok=True)
        return f"[ERROR] Failed {src_path.name}: {e}"


def _verify_one_pair(task: Tuple[Path, Path, int]) -> Tuple[str, int, float, bool]:
    deg_path, tgt_path, sr = task
    tgt, sr_t = sf.read(tgt_path, dtype="float32", always_2d=True)
    deg, sr_d = sf.read(deg_path, dtype="float32", always_2d=True)
    if sr_t != sr or sr_d != sr or len(tgt) != len(deg):
        return deg_path.name, 9999, 0.0, False
    v_lag, v_ncc = verify_sample_alignment(tgt, deg, sample_rate=sr, check_window_samples=64)
    return deg_path.name, v_lag, v_ncc, (v_lag == 0)


def verify_existing_dataset(dataset_dir: Path, sample_rate: int, workers: int) -> None:
    tasks = []
    for split in ("train", "val"):
        split_dir = dataset_dir / split
        tgt_dir = split_dir / "target"
        deg_dir = split_dir / "degraded"
        if not deg_dir.exists():
            deg_dir = split_dir / "opus"
        if not deg_dir.exists():
            continue
        for d_path in sorted(deg_dir.glob("*.wav")):
            t_stem = d_path.stem.split("__", 1)[0] if "__" in d_path.stem else d_path.stem
            t_path = tgt_dir / f"{t_stem}.wav"
            if t_path.exists():
                tasks.append((d_path, t_path, sample_rate))

    if not tasks:
        print(f"No pairs found to verify in {dataset_dir}")
        return

    mismatches = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_verify_one_pair, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Verifying sample alignment"):
            name, v_lag, v_ncc, ok = fut.result()
            if not ok or v_ncc < 0.85:
                mismatches += 1
                tqdm.write(f"[OFFSET DETECTED] {name}: lag={v_lag:+d} samples, ncc={v_ncc:.4f}")

    print(f"Verification complete: {len(tasks)} pairs checked, {mismatches} misaligned.")


def prepare_dataset(
    source_dir: Path,
    output_dir: Path,
    cfg: AudioConfig,
    codecs: List[str],
    workers: int,
    min_corr: float = 0.70,
    min_cutoff_hz: float = 18000.0,
    enable_stretch: bool = True,
) -> None:
    check_ffmpeg()
    for c in codecs:
        if c.strip().lower() not in ALLOWED_CODECS:
            raise ValueError(f"Unsupported codec '{c}'. Allowed: {sorted(ALLOWED_CODECS)}")

    if any(c.strip().lower() == "psx_xa" for c in codecs):
        psx_bin = find_psxavenc()
        if psx_bin:
            print(f"CD-XA encoder: using psxavenc ({psx_bin})")
        else:
            print("[WARN] psxavenc.exe not found; using FFmpeg adpcm_ms/adpcm_ima_wav fallback.")

    files = sorted(
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in LOSSLESS_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No lossless audio files found in {source_dir}")

    rng = random.Random(42)
    rng.shuffle(files)

    n_val = max(1, int(round(len(files) * cfg.val_split_ratio))) if len(files) > 1 else 0
    val_set = set(files[:n_val])

    for split in ("train", "val"):
        (output_dir / split / "target").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "degraded").mkdir(parents=True, exist_ok=True)

    ff_threads = 1 if workers > 1 else 0
    print(
        f"Found {len(files)} lossless files -> {len(files) - n_val} train / {n_val} val | "
        f"Codecs: {codecs} | Cutoff stretch: {enable_stretch} (min={min_cutoff_hz:.0f}Hz)"
    )

    tasks = [
        (
            idx, src_path, output_dir,
            "val" if src_path in val_set else "train",
            cfg, codecs, min_corr, min_cutoff_hz, enable_stretch, ff_threads,
        )
        for idx, src_path in enumerate(files)
    ]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_one_file, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Preparing pairs"):
            msg = fut.result()
            if msg.startswith("[WARN]") or msg.startswith("[ERROR]"):
                tqdm.write(msg)


if __name__ == "__main__":
    default_workers = max(1, min(12, os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description="Prepare yt_aac140 / yt_opus251 / napster_mp3 dataset")
    parser.add_argument("--source", type=Path, default=None, help="Folder of lossless audio files")
    parser.add_argument("--out", type=Path, required=True, help="Output/dataset directory")
    parser.add_argument(
        "--codecs",
        nargs="+",
        default=["yt_aac140", "yt_opus251", "mp3"],
        help="Allowed: yt_aac140 yt_opus251 mp3 aac_lc vorbis psx_xa",
    )
    parser.add_argument("--min-cutoff", type=float, default=18000.0, help="Skip files with cutoff below Hz")
    parser.add_argument("--no-cutoff-stretch", action="store_true", help="Disable 48kHz cutoff stretch")
    parser.add_argument("--verify-only", action="store_true", help="Audit an existing dataset for sample lag")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel worker processes")
    args = parser.parse_args()

    cfg = AudioConfig(val_split_ratio=args.val_ratio)
    if args.verify_only:
        verify_existing_dataset(args.out, cfg.sample_rate, workers=args.workers)
    else:
        if args.source is None:
            parser.error("--source is required unless --verify-only is specified")
        prepare_dataset(
            args.source,
            args.out,
            cfg,
            codecs=args.codecs,
            workers=args.workers,
            min_cutoff_hz=args.min_cutoff,
            enable_stretch=not args.no_cutoff_stretch,
        )