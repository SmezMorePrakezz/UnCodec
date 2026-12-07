from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        groups1 = min(8, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups1, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups1, out_ch)
        self.se = SqueezeExcite2d(out_ch)
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.shortcut(x))


class AxialTFBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.norm_f = nn.LayerNorm(channels)
        self.attn_f = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.norm_t = nn.LayerNorm(channels)
        self.attn_t = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape

        xf = x.permute(0, 3, 2, 1).reshape(b * t, f, c)
        xf_n = self.norm_f(xf)
        af, _ = self.attn_f(xf_n, xf_n, xf_n, need_weights=False)
        x = (xf + af).reshape(b, t, f, c).permute(0, 3, 2, 1)

        xt = x.permute(0, 2, 3, 1).reshape(b * f, t, c)
        xt_n = self.norm_t(xt)
        at, _ = self.attn_t(xt_n, xt_n, xt_n, need_weights=False)
        x = (xt + at).reshape(b, f, t, c).permute(0, 3, 1, 2)

        return x + self.ffn(x)


class MSComplexResUNet2D(nn.Module):
    MID_HARMONICS = (2, 3, 4, 5, 6, 8)
    SIDE_HARMONICS = (2, 3, 4)

    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int = 2048,
        power_comp: float = 0.3,
        base_channels: int = 32,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.power_comp = power_comp
        self.register_buffer("window", torch.hann_window(win_length))

        dims = [base_channels * m for m in channel_mults]
        self.num_levels = len(dims)

        # 4 complex M/S + 6 Mid harmonic folds + 3 Side harmonic folds + 1 freq coord = 14
        in_channels = 4 + len(self.MID_HARMONICS) + len(self.SIDE_HARMONICS) + 1
        self.stem = ResBlock2d(in_channels, dims[0], dropout=0.0)

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(self.num_levels - 1):
            self.encoders.append(ResBlock2d(dims[i], dims[i], dropout=dropout))
            self.downsamples.append(
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=4, stride=2, padding=1, bias=False)
            )

        bot_ch = dims[-1]
        self.bottleneck = nn.Sequential(
            ResBlock2d(bot_ch, bot_ch, dropout=dropout),
            AxialTFBlock(bot_ch, num_heads=num_heads, dropout=dropout),
            ResBlock2d(bot_ch, bot_ch, dropout=dropout),
        )

        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(self.num_levels - 1)):
            self.upsamples.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(dims[i + 1], dims[i], kernel_size=3, padding=1, bias=False),
                )
            )
            self.decoders.append(ResBlock2d(dims[i] * 2, dims[i], dropout=dropout))

        # Dedicated Tonal Head (temporally wider 3x5 conv encourages steady harmonic lines)
        self.tonal_head = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], kernel_size=(3, 5), padding=(1, 2)),
            nn.SiLU(inplace=True),
            nn.Conv2d(dims[0], 4, kernel_size=1),
        )
        nn.init.zeros_(self.tonal_head[-1].weight)
        nn.init.zeros_(self.tonal_head[-1].bias)

        # Dedicated Stochastic Noise Branch (gated by 1 - tonality)
        self.tonality_gate = nn.Conv2d(dims[0], 2, kernel_size=1)
        self.noise_amp_head = nn.Conv2d(dims[0], 2, kernel_size=1)
        self.noise_corr_head = nn.Conv2d(dims[0], 1, kernel_size=1)
        nn.init.constant_(self.noise_amp_head.bias, -4.5)
        nn.init.zeros_(self.noise_corr_head.weight)
        nn.init.zeros_(self.noise_corr_head.bias)

    def _compress(self, real: torch.Tensor, imag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
        scale = mag.pow(self.power_comp - 1.0)
        return real * scale, imag * scale

    def _decompress(self, real: torch.Tensor, imag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
        scale = mag.pow(1.0 / self.power_comp - 1.0)
        return real * scale, imag * scale

    def _stft_ms_compressed(self, ms_wave: torch.Tensor) -> torch.Tensor:
        b, c, t = ms_wave.shape
        with torch.amp.autocast("cuda", enabled=False):
            x = ms_wave.float().reshape(b * c, t)
            spec = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                return_complex=True,
            ).reshape(b, c, -1, (t // self.hop_length) + 1)
            re, im = self._compress(spec.real, spec.imag)
            return torch.stack([re[:, 0], im[:, 0], re[:, 1], im[:, 1]], dim=1)

    def _stft_correlated_unit_noise(
        self, shape_like_wave: torch.Tensor, f_bins: int, t_frames: int, rho: torch.Tensor
    ) -> torch.Tensor:
        """
        Generates STFT-consistent unit noise (B, 4, F, T_frames) where Mid and Side
        noise share correlation rho in (-1, 1) so hard-panned noise cancels cleanly in L/R.
        """
        b, c, t = shape_like_wave.shape
        with torch.amp.autocast("cuda", enabled=False):
            z = torch.randn(b * c, t, device=shape_like_wave.device, dtype=torch.float32)
            spec = torch.stft(
                z,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                return_complex=True,
            ).reshape(b, c, f_bins, t_frames)
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)
            re = spec.real / mag
            im = spec.imag / mag

            r = rho.float().squeeze(1)
            r_orth = torch.sqrt((1.0 - r.pow(2)).clamp_min(0.0))

            zm_re, zm_im = re[:, 0], im[:, 0]
            zs_re = r * zm_re + r_orth * re[:, 1]
            zs_im = r * zm_im + r_orth * im[:, 1]
            return torch.stack([zm_re, zm_im, zs_re, zs_im], dim=1)

    def _istft_ms_decompressed(self, comp_spec: torch.Tensor, length: int) -> torch.Tensor:
        b, _, f, tf = comp_spec.shape
        with torch.amp.autocast("cuda", enabled=False):
            comp_spec = comp_spec.float()
            re = torch.stack([comp_spec[:, 0], comp_spec[:, 2]], dim=1)
            im = torch.stack([comp_spec[:, 1], comp_spec[:, 3]], dim=1)
            re_d, im_d = self._decompress(re, im)
            spec = torch.complex(re_d, im_d).reshape(b * 2, f, tf)
            wave = torch.istft(
                spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                length=length,
            )
            return wave.reshape(b, 2, length)

    def _harmonic_fold(self, mag: torch.Tensor, harmonics: Tuple[int, ...]) -> torch.Tensor:
        """Linearly samples `mag` (B, 1, F, T) at sub-harmonics f / k for each k."""
        f_bins = mag.shape[2]
        f_grid = torch.arange(f_bins, device=mag.device, dtype=mag.dtype)
        folds = []
        for k in harmonics:
            f_src = f_grid / float(k)
            f0 = torch.floor(f_src).long().clamp(0, f_bins - 1)
            f1 = (f0 + 1).clamp(0, f_bins - 1)
            w = (f_src - f0.to(mag.dtype)).view(1, 1, f_bins, 1)
            folds.append((1.0 - w) * mag[:, :, f0, :] + w * mag[:, :, f1, :])
        return torch.cat(folds, dim=1)

    def forward(self, opus_ms_wave: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, t_samples = opus_ms_wave.shape
        in_comp = self._stft_ms_compressed(opus_ms_wave)
        _, _, f_bins, t_frames = in_comp.shape

        m_mag = torch.sqrt(in_comp[:, 0].pow(2) + in_comp[:, 1].pow(2) + 1e-8).unsqueeze(1)
        s_mag = torch.sqrt(in_comp[:, 2].pow(2) + in_comp[:, 3].pow(2) + 1e-8).unsqueeze(1)
        mid_folds = self._harmonic_fold(m_mag, self.MID_HARMONICS)
        side_folds = self._harmonic_fold(s_mag, self.SIDE_HARMONICS)

        f_coord = torch.linspace(-1.0, 1.0, f_bins, device=in_comp.device, dtype=in_comp.dtype)
        f_coord = f_coord.view(1, 1, f_bins, 1).expand(b, 1, f_bins, t_frames)

        x = torch.cat([in_comp, mid_folds, side_folds, f_coord], dim=1)

        mult = 2 ** (self.num_levels - 1)
        pad_f = (mult - f_bins % mult) % mult
        pad_t = (mult - t_frames % mult) % mult
        if pad_f > 0 or pad_t > 0:
            x = F.pad(x, (0, pad_t, 0, pad_f), mode="replicate")

        h = self.stem(x)
        skips = []
        for enc, down in zip(self.encoders, self.downsamples):
            h = enc(h)
            skips.append(h)
            h = down(h)

        h = self.bottleneck(h)

        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = dec(torch.cat([h, skip], dim=1))

        h_crop = h[:, :, :f_bins, :t_frames]

        # 1. Deterministic Tonal Residual
        delta_tonal = self.tonal_head(h_crop)

        # 2. Stochastic Noise Injection (pan-correlated between Mid & Side)
        alpha = torch.sigmoid(self.tonality_gate(h_crop))          # (B, 2, F, T)
        noise_amp = F.softplus(self.noise_amp_head(h_crop)) * 0.15  # (B, 2, F, T)
        rho = torch.tanh(self.noise_corr_head(h_crop))               # (B, 1, F, T)

        noise_scale = (1.0 - alpha) * noise_amp
        noise_scale_4ch = torch.stack(
            [noise_scale[:, 0], noise_scale[:, 0], noise_scale[:, 1], noise_scale[:, 1]], dim=1
        )
        z_unit = self._stft_correlated_unit_noise(
            opus_ms_wave, f_bins, t_frames, rho
        ).to(delta_tonal.dtype)

        pred_comp = in_comp + delta_tonal + noise_scale_4ch * z_unit
        restored_ms_wave = self._istft_ms_decompressed(pred_comp, length=t_samples)
        return restored_ms_wave, pred_comp