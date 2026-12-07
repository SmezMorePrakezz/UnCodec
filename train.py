import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from audio_utils import ms_to_lr
from config import AudioConfig, ModelConfig, STFTConfig, TrainConfig
from dataset import OpusRestorationDataset
from discriminator import (
    MultiResolutionSpecDiscriminator,
    discriminator_hinge_loss,
    generator_gan_and_fm_loss,
)
from losses import RestorationLoss
from model import MSComplexResUNet2D


def save_checkpoint_atomic(state: dict, path: Path) -> None:
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def compute_lsd_and_snr(
    pred_ms: torch.Tensor,
    target_ms: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    sample_rate: int = 48000,
) -> dict:
    with torch.no_grad():
        def snr(p, t):
            noise = torch.sum((t - p) ** 2, dim=-1) + 1e-10
            sig = torch.sum(t ** 2, dim=-1) + 1e-10
            return float((10.0 * torch.log10(sig / noise)).mean().item())

        snr_mid = snr(pred_ms[:, 0], target_ms[:, 0])
        snr_side = snr(pred_ms[:, 1], target_ms[:, 1])

        win = torch.hann_window(n_fft, device=pred_ms.device)
        b, c, t = pred_ms.shape
        p_spec = torch.stft(
            pred_ms.reshape(b * c, t), n_fft=n_fft, hop_length=hop_length, window=win, return_complex=True
        )
        t_spec = torch.stft(
            target_ms.reshape(b * c, t), n_fft=n_fft, hop_length=hop_length, window=win, return_complex=True
        )
        p_log = torch.log10(p_spec.abs().pow(2) + 1e-8)
        t_log = torch.log10(t_spec.abs().pow(2) + 1e-8)
        lsd_per_bin = torch.sqrt(torch.mean((t_log - p_log) ** 2, dim=-1))

        freqs = torch.linspace(0, sample_rate / 2, lsd_per_bin.shape[-1], device=pred_ms.device)
        hf_mask = freqs >= 10000.0

        return {
            "snr_mid": snr_mid,
            "snr_side": snr_side,
            "lsd_full": float(lsd_per_bin.mean().item()),
            "lsd_hf": float(lsd_per_bin[:, hf_mask].mean().item()),
        }


def train(
    dataset_dir: Path,
    checkpoint_dir: Path,
    audio_cfg: AudioConfig,
    stft_cfg: STFTConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    crops_per_file: int = 16,
    cache_ram_gb: float = 0.0,
    prefetch_factor: int = 4,
    val_every: int = 1,
    use_gan: bool = False,
    gan_start_epoch: int = 10,
    resume_path: Path | None = None,
    fresh: bool = False,
) -> None:
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print(f"Using device: {device} | GAN enabled: {use_gan} (starts ep {gan_start_epoch})")

    train_ds = OpusRestorationDataset(
        dataset_dir / "train",
        sample_rate=audio_cfg.sample_rate,
        crop_seconds=train_cfg.crop_seconds,
        is_train=True,
        crops_per_file_epoch=crops_per_file,
        cache_ram_gb=cache_ram_gb,
    )
    val_ds = OpusRestorationDataset(
        dataset_dir / "val",
        sample_rate=audio_cfg.sample_rate,
        crop_seconds=train_cfg.crop_seconds,
        is_train=False,
    )

    train_loader_kwargs = {
        "batch_size": train_cfg.batch_size,
        "shuffle": True,
        "num_workers": train_cfg.num_workers,
        "pin_memory": (device.type == "cuda"),
        "drop_last": True,
    }
    if train_cfg.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(train_ds, **train_loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = MSComplexResUNet2D(
        n_fft=stft_cfg.n_fft,
        hop_length=stft_cfg.hop_length,
        win_length=stft_cfg.win_length,
        power_comp=stft_cfg.power_compression,
        base_channels=model_cfg.base_channels,
        channel_mults=model_cfg.channel_mults,
        num_heads=model_cfg.num_heads,
        dropout=model_cfg.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params / 1e6:.2f}M | Batches/epoch: {len(train_loader)}")

    criterion = RestorationLoss(
        side_weight=1.25,
        n_fft=stft_cfg.n_fft,
        hop_length=stft_cfg.hop_length,
        win_length=stft_cfg.win_length,
        power_comp=stft_cfg.power_compression,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay, betas=(0.8, 0.99)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg.epochs, eta_min=train_cfg.min_lr
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(train_cfg.use_amp and device.type == "cuda"))

    disc = None
    opt_d = None
    sched_d = None
    disc_lr = None
    opt_d_lr = None
    sched_d_lr = None
    if use_gan:
        disc = MultiResolutionSpecDiscriminator().to(device)
        opt_d = torch.optim.AdamW(
            disc.parameters(), lr=train_cfg.lr * 0.5, weight_decay=train_cfg.weight_decay, betas=(0.8, 0.99)
        )
        sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_d, T_max=max(1, train_cfg.epochs - gan_start_epoch + 1), eta_min=train_cfg.min_lr
        )

        disc_lr = MultiResolutionSpecDiscriminator().to(device)
        opt_d_lr = torch.optim.AdamW(
            disc_lr.parameters(), lr=train_cfg.lr * 0.5, weight_decay=train_cfg.weight_decay, betas=(0.8, 0.99)
        )
        sched_d_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_d_lr, T_max=max(1, train_cfg.epochs - gan_start_epoch + 1), eta_min=train_cfg.min_lr
        )

    start_epoch = 1
    best_lsd = float("inf")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = checkpoint_dir / "val_samples"
    samples_dir.mkdir(exist_ok=True)

    # Auto-detect latest.pt or best.pt when --resume is not explicitly given
    if resume_path is None and not fresh:
        latest_ckpt = checkpoint_dir / "latest.pt"
        best_ckpt = checkpoint_dir / "best.pt"
        if latest_ckpt.exists():
            resume_path = latest_ckpt
        elif best_ckpt.exists():
            resume_path = best_ckpt

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        missing, _ = model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            print(f"Upgraded checkpoint with new layer(s): {missing} (resetting optimizer for fine-tuning)")
        else:
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if train_cfg.epochs > scheduler.T_max:
            scheduler.T_max = train_cfg.epochs

        if use_gan and "disc" in ckpt and disc is not None:
            disc.load_state_dict(ckpt["disc"])
            opt_d.load_state_dict(ckpt["opt_d"])
            sched_d.load_state_dict(ckpt["sched_d"])
        if use_gan and "disc_lr" in ckpt and disc_lr is not None:
            disc_lr.load_state_dict(ckpt["disc_lr"])
            opt_d_lr.load_state_dict(ckpt["opt_d_lr"])
            sched_d_lr.load_state_dict(ckpt["sched_d_lr"])

        start_epoch = ckpt["epoch"] + 1
        best_lsd = ckpt.get("best_lsd", float("inf"))
        print(f"Auto-resumed from {resume_path} -> continuing at epoch {start_epoch} (best_lsd={best_lsd:.4f})")

    if start_epoch > train_cfg.epochs:
        print(
            f"Checkpoint is already at epoch {start_epoch - 1} (>= --epochs {train_cfg.epochs}). "
            f"Increase --epochs to train longer, or pass --fresh to start over."
        )
        return

    for epoch in range(start_epoch, train_cfg.epochs + 1):
        model.train()
        if disc is not None:
            disc.train()
        if disc_lr is not None:
            disc_lr.train()
        gan_active = use_gan and (disc is not None) and (disc_lr is not None) and (epoch >= gan_start_epoch)

        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{train_cfg.epochs} [Train]")

        for opus_ms, target_ms in pbar:
            opus_ms = opus_ms.to(device, non_blocking=True)
            target_ms = target_ms.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(train_cfg.use_amp and device.type == "cuda")):
                pred_ms, pred_comp = model(opus_ms)
                target_comp = model._stft_ms_compressed(target_ms)

            if gan_active:
                pred_lr_det = torch.stack(
                    [pred_ms[:, 0] + pred_ms[:, 1], pred_ms[:, 0] - pred_ms[:, 1]], dim=1
                ).detach()
                target_lr = torch.stack(
                    [target_ms[:, 0] + target_ms[:, 1], target_ms[:, 0] - target_ms[:, 1]], dim=1
                )

                opt_d.zero_grad(set_to_none=True)
                opt_d_lr.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(train_cfg.use_amp and device.type == "cuda")):
                    loss_d_ms = discriminator_hinge_loss(disc(target_ms)[0], disc(pred_ms.detach())[0])
                    loss_d_lr = discriminator_hinge_loss(disc_lr(target_lr)[0], disc_lr(pred_lr_det)[0])
                    loss_d = 0.5 * (loss_d_ms + loss_d_lr)
                scaler.scale(loss_d).backward()
                scaler.unscale_(opt_d)
                scaler.unscale_(opt_d_lr)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), train_cfg.grad_clip)
                torch.nn.utils.clip_grad_norm_(disc_lr.parameters(), train_cfg.grad_clip)
                scaler.step(opt_d)
                scaler.step(opt_d_lr)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(train_cfg.use_amp and device.type == "cuda")):
                loss_g, stats = criterion(pred_ms, target_ms, pred_comp, target_comp)
                if gan_active:
                    pred_lr_g = torch.stack(
                        [pred_ms[:, 0] + pred_ms[:, 1], pred_ms[:, 0] - pred_ms[:, 1]], dim=1
                    )
                    target_lr_g = torch.stack(
                        [target_ms[:, 0] + target_ms[:, 1], target_ms[:, 0] - target_ms[:, 1]], dim=1
                    )
                    r_log_ms, r_f_ms = disc(target_ms)
                    f_log_ms, f_f_ms = disc(pred_ms)
                    adv_ms, fm_ms = generator_gan_and_fm_loss(r_log_ms, f_log_ms, r_f_ms, f_f_ms)

                    r_log_lr, r_f_lr = disc_lr(target_lr_g)
                    f_log_lr, f_f_lr = disc_lr(pred_lr_g)
                    adv_lr, fm_lr = generator_gan_and_fm_loss(r_log_lr, f_log_lr, r_f_lr, f_f_lr)

                    loss_g = loss_g + 0.5 * (0.4 * adv_ms + 0.6 * adv_lr) + 2.0 * (0.4 * fm_ms + 0.6 * fm_lr)

            scaler.scale(loss_g).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += stats["total"]
            pbar.set_postfix(
                loss=f"{stats['total']:.3f}",
                if_t=f"{stats['if_tonal']:.3f}",
                sf=f"{stats['flatness']:.3f}",
                grad=f"{stats['grad']:.3f}",
            )

        scheduler.step()
        if gan_active:
            sched_d.step()
            sched_d_lr.step()
        avg_train_loss = running_loss / max(1, len(train_loader))

        ckpt_state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_lsd": best_lsd,
            "stft_cfg": stft_cfg.__dict__,
            "model_cfg": model_cfg.__dict__,
            "audio_cfg": audio_cfg.__dict__,
        }
        if disc is not None:
            ckpt_state["disc"] = disc.state_dict()
            ckpt_state["opt_d"] = opt_d.state_dict()
            ckpt_state["sched_d"] = sched_d.state_dict()
        if disc_lr is not None:
            ckpt_state["disc_lr"] = disc_lr.state_dict()
            ckpt_state["opt_d_lr"] = opt_d_lr.state_dict()
            ckpt_state["sched_d_lr"] = sched_d_lr.state_dict()

        if epoch % val_every == 0 or epoch == train_cfg.epochs:
            model.eval()
            val_losses = []
            metrics_acc = {"snr_mid": [], "snr_side": [], "lsd_full": [], "lsd_hf": []}

            with torch.no_grad():
                for b_idx, (opus_ms, target_ms) in enumerate(val_loader):
                    opus_ms = opus_ms.to(device, non_blocking=True)
                    target_ms = target_ms.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(train_cfg.use_amp and device.type == "cuda")):
                        pred_ms, pred_comp = model(opus_ms)
                        target_comp = model._stft_ms_compressed(target_ms)
                        _, stats = criterion(pred_ms, target_ms, pred_comp, target_comp)
                    val_losses.append(stats["total"])

                    m = compute_lsd_and_snr(
                        pred_ms.float(), target_ms.float(), stft_cfg.n_fft, stft_cfg.hop_length, audio_cfg.sample_rate
                    )
                    for k in metrics_acc:
                        metrics_acc[k].append(m[k])

                    if b_idx == 0 and (epoch % 5 == 0 or epoch == 1):
                        in_lr = ms_to_lr(opus_ms[0].cpu().numpy().T)
                        out_lr = np.clip(ms_to_lr(pred_ms[0].float().cpu().numpy().T), -1.0, 1.0)
                        tgt_lr = ms_to_lr(target_ms[0].cpu().numpy().T)
                        sf.write(samples_dir / f"ep{epoch:03d}_opus.wav", in_lr, audio_cfg.sample_rate, subtype="PCM_24")
                        sf.write(samples_dir / f"ep{epoch:03d}_restored.wav", out_lr, audio_cfg.sample_rate, subtype="PCM_24")
                        sf.write(samples_dir / f"ep{epoch:03d}_target.wav", tgt_lr, audio_cfg.sample_rate, subtype="PCM_24")

            avg_val_loss = float(np.mean(val_losses))
            mean_m = {k: float(np.mean(v)) for k, v in metrics_acc.items()}
            print(
                f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"SNR(M/S): {mean_m['snr_mid']:.2f}/{mean_m['snr_side']:.2f} dB | "
                f"LSD(Full/HF>10k): {mean_m['lsd_full']:.3f}/{mean_m['lsd_hf']:.3f}"
            )

            if mean_m["lsd_full"] < best_lsd:
                best_lsd = mean_m["lsd_full"]
                ckpt_state["best_lsd"] = best_lsd
                save_checkpoint_atomic(ckpt_state, checkpoint_dir / "best.pt")
                print(f"  -> Saved new best checkpoint (LSD_full={best_lsd:.4f})")
        else:
            print(f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f}")

        save_checkpoint_atomic(ckpt_state, checkpoint_dir / "latest.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 2D Mid-Side Opus Restoration Model")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset directory")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch", type=int, default=4)
    parser.add_argument("--crops-per-file", type=int, default=16)
    parser.add_argument("--cache-ram-gb", type=float, default=0.0)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--use-gan", action="store_true", help="Enable Multi-Resolution Spec Discriminator")
    parser.add_argument("--gan-start-epoch", type=int, default=10)
    parser.add_argument("--resume", type=Path, default=None, help="Explicit checkpoint path to resume from")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and start from epoch 1")
    args = parser.parse_args()

    t_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.workers,
    )
    train(
        args.dataset,
        args.checkpoints,
        AudioConfig(),
        STFTConfig(),
        ModelConfig(),
        t_cfg,
        crops_per_file=args.crops_per_file,
        cache_ram_gb=args.cache_ram_gb,
        prefetch_factor=args.prefetch,
        val_every=args.val_every,
        use_gan=args.use_gan,
        gan_start_epoch=args.gan_start_epoch,
        resume_path=args.resume,
        fresh=args.fresh,
    )