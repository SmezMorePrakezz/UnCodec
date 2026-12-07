from dataclasses import dataclass


@dataclass
class AudioConfig:
    sample_rate: int = 48000          # Opus native rate & YouTube format 251 rate
    channels: int = 2                 # Stereo
    opus_bitrate: str = "128k"        # YouTube Opus ~128kbps
    opus_container: str = "webm"      # YouTube serves Opus 251 in WebM
    opus_compression_level: int = 10
    max_align_shift_ms: float = 200.0 # Search window for sample alignment
    val_split_ratio: float = 0.1


@dataclass
class STFTConfig:
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    power_compression: float = 0.3    # Compresses dynamic range so quiet highs are visible


@dataclass
class ModelConfig:
    base_channels: int = 32
    channel_mults: tuple = (1, 2, 4, 8)
    num_heads: int = 4
    dropout: float = 0.05


@dataclass
class TrainConfig:
    crop_seconds: float = 3.0         # 3.0s = 144,000 samples per training crop
    batch_size: int = 4
    epochs: int = 100
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 4
    use_amp: bool = True
    seed: int = 42