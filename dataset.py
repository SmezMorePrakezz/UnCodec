from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from audio_utils import lr_to_ms


class OpusRestorationDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        sample_rate: int = 48000,
        crop_seconds: float = 3.0,
        is_train: bool = True,
        crops_per_file_epoch: int = 16,
        cache_ram_gb: float = 0.0,
    ):
        self.target_dir = split_dir / "target"
        self.degraded_dir = split_dir / "degraded"
        self.opus_dir = split_dir / "opus"
        self.sample_rate = sample_rate
        self.crop_samples = int(round(crop_seconds * sample_rate))
        self.is_train = is_train
        self.crops_per_file_epoch = crops_per_file_epoch if is_train else 1

        self.pairs: List[Tuple[Path, Path, int]] = []

        if self.degraded_dir.exists():
            # Multi-codec layout: degraded/<stem>__<codec>.wav -> target/<stem>.wav
            for d_path in sorted(self.degraded_dir.glob("*.wav")):
                target_stem = d_path.stem.split("__", 1)[0] if "__" in d_path.stem else d_path.stem
                t_path = self.target_dir / f"{target_stem}.wav"
                if t_path.exists():
                    info = sf.info(t_path)
                    self.pairs.append((d_path, t_path, info.frames))
        elif self.opus_dir.exists():
            # Legacy 1-to-1 opus layout
            for t_path in sorted(self.target_dir.glob("*.wav")):
                o_path = self.opus_dir / t_path.name
                if o_path.exists():
                    info = sf.info(t_path)
                    self.pairs.append((o_path, t_path, info.frames))

        if not self.pairs:
            raise RuntimeError(f"No matched WAV pairs found in {split_dir}")

        self.val_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.pairs)
        self.train_deg_cache: Dict[int, torch.Tensor] = {}
        self.train_tgt_cache: Dict[Path, torch.Tensor] = {}

        if not self.is_train:
            self._preload_val_crops(max_bytes=int(2.0 * (1024 ** 3)))
        elif cache_ram_gb > 0.0:
            self._preload_train_tracks(max_bytes=int(cache_ram_gb * (1024 ** 3)))

    def _preload_val_crops(self, max_bytes: int) -> None:
        used_bytes = 0
        for i, (deg_path, target_path, total_frames) in enumerate(self.pairs):
            t_lr, d_lr = self._read_crop_from_disk(
                deg_path, target_path, total_frames, start=max(0, (total_frames - self.crop_samples) // 2)
            )
            est = t_lr.nbytes + d_lr.nbytes
            if used_bytes + est > max_bytes:
                break
            d_ms = torch.from_numpy(lr_to_ms(d_lr).T.copy()).float()
            t_ms = torch.from_numpy(lr_to_ms(t_lr).T.copy()).float()
            self.val_cache[i] = (d_ms, t_ms)
            used_bytes += est

    def _preload_train_tracks(self, max_bytes: int) -> None:
        used_bytes = 0
        cached_pairs = 0
        for i, (deg_path, target_path, _) in enumerate(
            tqdm(self.pairs, desc="Caching training audio in shared RAM", leave=False)
        ):
            added = 0
            if target_path not in self.train_tgt_cache:
                t_lr, _ = sf.read(target_path, dtype="float32", always_2d=True)
                added += t_lr.nbytes
                if used_bytes + added > max_bytes:
                    break
                self.train_tgt_cache[target_path] = torch.from_numpy(t_lr).share_memory_()
                used_bytes += t_lr.nbytes

            d_lr, _ = sf.read(deg_path, dtype="float32", always_2d=True)
            if used_bytes + d_lr.nbytes > max_bytes:
                break
            self.train_deg_cache[i] = torch.from_numpy(d_lr).share_memory_()
            used_bytes += d_lr.nbytes
            cached_pairs += 1

        print(
            f"Cached {cached_pairs}/{len(self.pairs)} degraded pairs "
            f"({len(self.train_tgt_cache)} unique targets, {used_bytes / (1024 ** 3):.2f} GB)"
        )

    def _read_crop_from_disk(
        self, deg_path: Path, target_path: Path, total_frames: int, start: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        if total_frames >= self.crop_samples:
            target_lr, _ = sf.read(
                target_path, start=start, frames=self.crop_samples, dtype="float32", always_2d=True
            )
            deg_lr, _ = sf.read(
                deg_path, start=start, frames=self.crop_samples, dtype="float32", always_2d=True
            )
        else:
            target_lr, _ = sf.read(target_path, dtype="float32", always_2d=True)
            deg_lr, _ = sf.read(deg_path, dtype="float32", always_2d=True)
            pad_len = self.crop_samples - len(target_lr)
            target_lr = np.pad(target_lr, ((0, pad_len), (0, 0)), mode="constant")
            deg_lr = np.pad(deg_lr, ((0, pad_len), (0, 0)), mode="constant")
        return target_lr, deg_lr

    def __len__(self) -> int:
        return len(self.pairs) * self.crops_per_file_epoch

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file_idx = idx % len(self.pairs)
        deg_path, target_path, total_frames = self.pairs[file_idx]

        if not self.is_train:
            cached_val = self.val_cache[file_idx]
            if cached_val is not None:
                return cached_val
            start = max(0, (total_frames - self.crop_samples) // 2)
            target_lr, deg_lr = self._read_crop_from_disk(deg_path, target_path, total_frames, start)
            return (
                torch.from_numpy(lr_to_ms(deg_lr).T.astype(np.float32)),
                torch.from_numpy(lr_to_ms(target_lr).T.astype(np.float32)),
            )

        if file_idx in self.train_deg_cache and target_path in self.train_tgt_cache:
            d_full = self.train_deg_cache[file_idx]
            t_full = self.train_tgt_cache[target_path]
            total_frames = len(t_full)
            if total_frames >= self.crop_samples:
                for _ in range(4):
                    start = int(np.random.randint(0, total_frames - self.crop_samples + 1))
                    t_slice = t_full[start : start + self.crop_samples]
                    if float(torch.sqrt(torch.mean(t_slice ** 2))) > 1e-4:
                        break
                d_slice = d_full[start : start + self.crop_samples]
                target_lr = t_slice.numpy().copy()
                deg_lr = d_slice.numpy().copy()
            else:
                pad_len = self.crop_samples - total_frames
                target_lr = np.pad(t_full.numpy(), ((0, pad_len), (0, 0)), mode="constant")
                deg_lr = np.pad(d_full.numpy(), ((0, pad_len), (0, 0)), mode="constant")
        else:
            if total_frames >= self.crop_samples:
                for _ in range(2):
                    start = int(np.random.randint(0, total_frames - self.crop_samples + 1))
                    target_lr, deg_lr = self._read_crop_from_disk(
                        deg_path, target_path, total_frames, start
                    )
                    if np.sqrt(np.mean(target_lr ** 2)) > 1e-4:
                        break
            else:
                target_lr, deg_lr = self._read_crop_from_disk(deg_path, target_path, total_frames, 0)

        if np.random.rand() < 0.5:
            target_lr = target_lr[:, ::-1].copy()
            deg_lr = deg_lr[:, ::-1].copy()

        gain = float(np.random.uniform(0.7, 1.0))
        target_lr *= gain
        deg_lr *= gain

        return (
            torch.from_numpy(lr_to_ms(deg_lr).T.astype(np.float32)),
            torch.from_numpy(lr_to_ms(target_lr).T.astype(np.float32)),
        )