from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
        hop_sizes: Tuple[int, ...] = (128, 256, 512, 1024, 2048),
        win_lengths: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, w in enumerate(win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(w))

    def _stft_mag(self, x: torch.Tensor, n_fft: int, hop: int, win: int, window: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            x, n_fft=n_fft, hop_length=hop, win_length=win,
            window=window, center=True, return_complex=True,
        )
        return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, t = pred.shape
        p_flat = pred.float().reshape(b * c, t)
        t_flat = target.float().reshape(b * c, t)

        sc_loss = 0.0
        mag_loss = 0.0
        grad_loss = 0.0
        grad_count = 0

        with torch.amp.autocast("cuda", enabled=False):
            for i, (n_fft, hop, win) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                if t < win:
                    continue
                window = getattr(self, f"window_{i}")
                p_mag = self._stft_mag(p_flat, n_fft, hop, win, window)
                t_mag = self._stft_mag(t_flat, n_fft, hop, win, window)

                num = torch.linalg.norm(t_mag - p_mag, ord="fro", dim=(-2, -1))
                den = torch.linalg.norm(t_mag, ord="fro", dim=(-2, -1)) + 1e-6
                sc_loss = sc_loss + torch.mean(num / den)

                p_log = torch.log(p_mag + 1e-7)
                t_log = torch.log(t_mag + 1e-7)
                mag_loss = mag_loss + F.l1_loss(p_log, t_log)

                if n_fft >= 2048:
                    df_loss = F.l1_loss(p_log[:, 1:, :] - p_log[:, :-1, :], t_log[:, 1:, :] - t_log[:, :-1, :])
                    dt_loss = F.l1_loss(p_log[:, :, 1:] - p_log[:, :, :-1], t_log[:, :, 1:] - t_log[:, :, :-1])
                    grad_loss = grad_loss + (df_loss + dt_loss)
                    grad_count += 1

        n_scales = max(1, len(self.fft_sizes))
        return (sc_loss + mag_loss) / n_scales, grad_loss / max(1, grad_count)


class TonalNoiseDiscriminationLoss(nn.Module):
    def __init__(self, n_fft: int = 2048, hop_length: int = 512, band_bins: int = 16):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.band_bins = band_bins
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, t = pred.shape
        p_flat = pred.float().reshape(b * c, t)
        t_flat = target.float().reshape(b * c, t)

        with torch.amp.autocast("cuda", enabled=False):
            p_spec = torch.stft(
                p_flat, n_fft=self.n_fft, hop_length=self.hop_length,
                window=self.window, center=True, return_complex=True
            )
            t_spec = torch.stft(
                t_flat, n_fft=self.n_fft, hop_length=self.hop_length,
                window=self.window, center=True, return_complex=True
            )

            p_mag = torch.sqrt(p_spec.real.pow(2) + p_spec.imag.pow(2) + 1e-8)
            t_mag = torch.sqrt(t_spec.real.pow(2) + t_spec.imag.pow(2) + 1e-8)

            p_ure, p_uim = p_spec.real / p_mag, p_spec.imag / p_mag
            t_ure, t_uim = t_spec.real / t_mag, t_spec.imag / t_mag

            p_ct_re = p_ure[:, :, 1:] * p_ure[:, :, :-1] + p_uim[:, :, 1:] * p_uim[:, :, :-1]
            p_ct_im = p_uim[:, :, 1:] * p_ure[:, :, :-1] - p_ure[:, :, 1:] * p_uim[:, :, :-1]
            t_ct_re = t_ure[:, :, 1:] * t_ure[:, :, :-1] + t_uim[:, :, 1:] * t_uim[:, :, :-1]
            t_ct_im = t_uim[:, :, 1:] * t_ure[:, :, :-1] - t_ure[:, :, 1:] * t_uim[:, :, :-1]

            sm_re = F.avg_pool2d(t_ct_re.unsqueeze(1), kernel_size=(1, 5), stride=1, padding=(0, 2)).squeeze(1)
            sm_im = F.avg_pool2d(t_ct_im.unsqueeze(1), kernel_size=(1, 5), stride=1, padding=(0, 2)).squeeze(1)
            coherence = torch.sqrt(sm_re.pow(2) + sm_im.pow(2) + 1e-8)
            tonal_mask = ((coherence - 0.50) / 0.50).clamp(0.0, 1.0)

            mag_w = t_mag[:, :, 1:].clamp_max(20.0).pow(0.3)
            if_loss = torch.mean(
                mag_w * tonal_mask * (torch.abs(p_ct_re - t_ct_re) + torch.abs(p_ct_im - t_ct_im))
            )

            p_pow = p_mag.pow(2).unfold(dimension=-2, size=self.band_bins, step=self.band_bins // 2)
            t_pow = t_mag.pow(2).unfold(dimension=-2, size=self.band_bins, step=self.band_bins // 2)

            p_sf = torch.exp(torch.mean(torch.log(p_pow + 1e-8), dim=-1)) / (torch.mean(p_pow, dim=-1) + 1e-8)
            t_mean_pow = torch.mean(t_pow, dim=-1)
            t_sf = torch.exp(torch.mean(torch.log(t_pow + 1e-8), dim=-1)) / (t_mean_pow + 1e-8)

            band_w = t_mean_pow.pow(0.15).clamp_max(1.5)
            sf_loss = torch.mean(band_w * torch.abs(p_sf - t_sf))

        return if_loss, sf_loss


class RestorationLoss(nn.Module):
    def __init__(
        self,
        side_weight: float = 1.25,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int = 2048,
        power_comp: float = 0.3,
    ):
        super().__init__()
        self.side_weight = side_weight
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.power_comp = power_comp
        self.register_buffer("window", torch.hann_window(win_length))

        self.mr_stft = MultiResolutionSTFTLoss()
        self.tonal_noise = TonalNoiseDiscriminationLoss(n_fft=n_fft, hop_length=hop_length)

    def _stft_compressed(self, wave: torch.Tensor) -> torch.Tensor:
        b, c, t = wave.shape
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                wave.float().reshape(b * c, t),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                return_complex=True,
            )
            spec = spec.reshape(b, c, spec.shape[-2], spec.shape[-1])
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-8)
            scale = mag.pow(self.power_comp - 1.0)
            re, im = spec.real * scale, spec.imag * scale
            return torch.stack([re[:, 0], im[:, 0], re[:, 1], im[:, 1]], dim=1)

    def forward(
        self,
        pred_ms_wave: torch.Tensor,
        target_ms_wave: torch.Tensor,
        pred_comp_spec: torch.Tensor,
        target_comp_spec: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        # Reconstruct L/R stereo waveforms cleanly
        pred_lr = torch.stack(
            [pred_ms_wave[:, 0] + pred_ms_wave[:, 1], pred_ms_wave[:, 0] - pred_ms_wave[:, 1]], dim=1
        )
        target_lr = torch.stack(
            [target_ms_wave[:, 0] + target_ms_wave[:, 1], target_ms_wave[:, 0] - target_ms_wave[:, 1]], dim=1
        )

        # 1. Compressed Complex STFT L1 in BOTH Mid/Side and Left/Right
        mid_spec_l1 = F.l1_loss(pred_comp_spec[:, :2], target_comp_spec[:, :2])
        side_spec_l1 = F.l1_loss(pred_comp_spec[:, 2:], target_comp_spec[:, 2:])
        ms_spec_loss = mid_spec_l1 + self.side_weight * side_spec_l1

        pred_lr_comp = self._stft_compressed(pred_lr)
        target_lr_comp = self._stft_compressed(target_lr)
        lr_spec_loss = F.l1_loss(pred_lr_comp, target_lr_comp)

        spec_loss = 0.5 * ms_spec_loss + 0.8 * lr_spec_loss

        # 2. Multi-Resolution STFT + 2D Spectral Gradients in BOTH M/S and L/R
        mr_ms, grad_ms = self.mr_stft(pred_ms_wave, target_ms_wave)
        mr_lr, grad_lr = self.mr_stft(pred_lr, target_lr)
        mr_avg = 0.4 * mr_ms + 0.6 * mr_lr
        grad_loss = 0.4 * grad_ms + 0.6 * grad_lr

        # 3. Tonal IF Coherence + Band Spectral Flatness in BOTH M/S and L/R
        if_ms, sf_ms = self.tonal_noise(pred_ms_wave, target_ms_wave)
        if_lr, sf_lr = self.tonal_noise(pred_lr, target_lr)
        if_loss = 0.4 * if_ms + 0.6 * if_lr
        sf_loss = 0.4 * sf_ms + 0.6 * sf_lr

        # 4. Time-domain L1 in BOTH M/S and L/R
        wave_l1 = 0.5 * F.l1_loss(pred_ms_wave, target_ms_wave) + 0.5 * F.l1_loss(pred_lr, target_lr)

        total = (
            1.8 * spec_loss
            + 1.5 * mr_avg
            + 1.0 * grad_loss
            + 1.5 * if_loss
            + 2.0 * sf_loss
            + 0.4 * wave_l1
        )
        stats = {
            "total": float(total.item()),
            "spec_lr": float(lr_spec_loss.item()),
            "mr_stft": float(mr_avg.item()),
            "grad": float(grad_loss.item()),
            "if_tonal": float(if_loss.item()),
            "flatness": float(sf_loss.item()),
        }
        return total, stats