import argparse
import subprocess
import tempfile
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
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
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
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    audio_lr = load_any_audio_48k(input_path, sample_rate=sr)
    orig_len = len(audio_lr)
    audio_ms = lr_to_ms(audio_lr)  # (N, 2)

    chunk_len = int(round(chunk_seconds * sr))
    hop_len = max(1, int(round(chunk_len * (1.0 - overlap_ratio))))

    # Pad ends so overlap-add weights are uniform across the full signal
    pad_total = chunk_len
    padded_ms = np.pad(audio_ms, ((pad_total, pad_total), (0, 0)), mode="constant")
    n_pad = len(padded_ms)

    window = np.hanning(chunk_len).astype(np.float32)[:, None]
    out_acc = np.zeros_like(padded_ms, dtype=np.float32)
    win_acc = np.zeros((n_pad, 1), dtype=np.float32)

    starts = list(range(0, max(1, n_pad - chunk_len + 1), hop_len))
    if starts[-1] + chunk_len < n_pad:
        starts.append(n_pad - chunk_len)

    for s in tqdm(starts, desc=f"Restoring {input_path.name}"):
        chunk = padded_ms[s : s + chunk_len]
        if len(chunk) < chunk_len:
            chunk = np.pad(chunk, ((0, chunk_len - len(chunk)), (0, 0)), mode="constant")

        inp = torch.from_numpy(chunk.T).unsqueeze(0).to(device)  # (1, 2, chunk_len)
        pred_ms, _ = model(inp)
        pred_np = pred_ms[0].cpu().numpy().T  # (chunk_len, 2)

        valid = min(chunk_len, n_pad - s)
        out_acc[s : s + valid] += pred_np[:valid] * window[:valid]
        win_acc[s : s + valid] += window[:valid]

    restored_ms = out_acc / np.maximum(win_acc, 1e-8)
    restored_ms = restored_ms[pad_total : pad_total + orig_len]
    restored_lr = np.clip(ms_to_lr(restored_ms), -1.0, 1.0)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_wav, restored_lr, sr, subtype="PCM_24")
    print(f"Saved restored 48kHz 24-bit lossless WAV -> {output_wav}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restore 128kbps Opus audio to lossless WAV")
    parser.add_argument("--input", type=Path, required=True, help="Input .webm/.opus/.wav audio")
    parser.add_argument("--output", type=Path, required=True, help="Output restored .wav path")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--chunk-sec", type=float, default=4.0)
    args = parser.parse_args()

    restore_file(args.input, args.output, args.checkpoint, chunk_seconds=args.chunk_sec)