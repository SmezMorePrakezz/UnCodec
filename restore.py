import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from audio_utils import check_ffmpeg, lr_to_ms, ms_to_lr
from model import MSComplexResUNet2D


def load_any_audio_48k(input_path: Path, sample_rate: int = 48000) -> np.ndarray:
    if input_path.suffix.lower() == ".wav":
        audio, sr = sf.read(input_path, dtype="float32", always_2d=True)
        if sr == sample_rate and audio.shape[1] == 2:
            return audio

    check_ffmpeg()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "decoded_48k.wav"
        in_fmt = ["-f", "psxstr"] if input_path.suffix.lower() in {".xa", ".str"} else []
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            *in_fmt,
            "-i", str(input_path),
            "-af", f"aresample=resampler=soxr:precision=28:cutoff=0.96:cheby=1:osr={sample_rate}",
            "-ar", str(sample_rate),
            "-ac", "2",
            "-c:a", "pcm_s24le",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True)
        audio, _ = sf.read(tmp_wav, dtype="float32", always_2d=True)
        return audio


@torch.no_grad()
def restore_file(
    input_path: Path,
    output_wav: Path,
    checkpoint_path: Path,
    chunk_seconds: float = 4.0,
    overlap_ratio: float = 0.5,
    batch_size: int = 4,
    force_cpu: bool = False,
) -> None:
    if force_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
        batch_size = 1
        print("Using device: cpu (WARNING: running on CPU)")
    else:
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        print(f"Using device: cuda ({torch.cuda.get_device_name(0)}) | Batch size: {batch_size} | FP16 autocast")

    t0 = time.time()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    epoch = ckpt.get("epoch")
    if epoch is not None:
        prefix = f"ep{int(epoch):03d}_"
        if not output_wav.name.startswith(prefix):
            output_wav = output_wav.with_name(prefix + output_wav.name)

    stft_cfg = ckpt["stft_cfg"]
    model_cfg = ckpt["model_cfg"]
    sr = ckpt["audio_cfg"]["sample_rate"]

    model = MSComplexResUNet2D(
        n_fft=stft_cfg["n_fft"],
        hop_length=stft_cfg["hop_length"],
        win_length=stft_cfg["win_length"],
        power_comp=stft_cfg["power_compression"],
        base_channels=model_cfg["base_channels"],
        channel_mults=tuple(model_cfg["channel_mults"]),
        num_heads=model_cfg["num_heads"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    print(f"Decoding '{input_path.name}' to {sr} Hz...")
    t_dec = time.time()
    audio_lr = load_any_audio_48k(input_path, sample_rate=sr)
    print(f"Decoded in {time.time() - t_dec:.2f}s | Model+load elapsed: {time.time() - t0:.2f}s")

    orig_len = len(audio_lr)
    audio_ms = lr_to_ms(audio_lr)

    chunk_len = int(round(chunk_seconds * sr))
    hop_len = max(1, int(round(chunk_len * (1.0 - overlap_ratio))))

    pad_total = chunk_len
    padded_ms = np.pad(audio_ms, ((pad_total, pad_total), (0, 0)), mode="constant")
    n_pad = len(padded_ms)

    window = np.hanning(chunk_len).astype(np.float32)[:, None]
    out_acc = np.zeros_like(padded_ms, dtype=np.float32)
    win_acc = np.zeros((n_pad, 1), dtype=np.float32)

    starts = list(range(0, max(1, n_pad - chunk_len + 1), hop_len))
    if starts[-1] + chunk_len < n_pad:
        starts.append(n_pad - chunk_len)

    t_inf = time.time()
    for i in tqdm(range(0, len(starts), batch_size), desc=f"Restoring {input_path.name}"):
        batch_starts = starts[i : i + batch_size]
        chunks = []
        for s in batch_starts:
            chunk = padded_ms[s : s + chunk_len]
            if len(chunk) < chunk_len:
                chunk = np.pad(chunk, ((0, chunk_len - len(chunk)), (0, 0)), mode="constant")
            chunks.append(chunk.T)

        inp = torch.from_numpy(np.stack(chunks, axis=0)).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred_ms, _ = model(inp)
        preds_np = pred_ms.float().cpu().numpy()

        for b_idx, s in enumerate(batch_starts):
            pred_np = preds_np[b_idx].T
            valid = min(chunk_len, n_pad - s)
            out_acc[s : s + valid] += pred_np[:valid] * window[:valid]
            win_acc[s : s + valid] += window[:valid]

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Inference finished in {time.time() - t_inf:.2f}s")

    restored_ms = out_acc / np.maximum(win_acc, 1e-8)
    restored_ms = restored_ms[pad_total : pad_total + orig_len]
    restored_lr = np.clip(ms_to_lr(restored_ms), -1.0, 1.0)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_wav, restored_lr, sr, subtype="PCM_24")
    print(f"Saved restored 48kHz 24-bit lossless WAV -> {output_wav}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restore lossy audio to lossless WAV")
    parser.add_argument("--input", type=Path, required=True, help="Input audio path")
    parser.add_argument("--output", type=Path, required=True, help="Output restored .wav path")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--chunk-sec", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=4, help="Chunks processed in parallel on GPU")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    restore_file(
        args.input,
        args.output,
        args.checkpoint,
        chunk_seconds=args.chunk_sec,
        batch_size=args.batch_size,
        force_cpu=args.cpu,
    )