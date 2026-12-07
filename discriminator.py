from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecSubDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

        def sn_conv(in_c, out_c, k, s, p):
            return nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, k, stride=s, padding=p))

        self.layers = nn.ModuleList([
            nn.Sequential(sn_conv(2, 32, (3, 9), (1, 1), (1, 4)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(sn_conv(32, 32, (3, 9), (2, 2), (1, 4)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(sn_conv(32, 64, (3, 5), (2, 2), (1, 2)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(sn_conv(64, 128, (3, 5), (2, 2), (1, 2)), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(sn_conv(128, 128, (3, 3), (1, 1), (1, 1)), nn.LeakyReLU(0.2, inplace=True)),
        ])
        self.out = sn_conv(128, 1, (3, 3), (1, 1), (1, 1))

    def _log_mag(self, ms_wave: torch.Tensor) -> torch.Tensor:
        b, c, t = ms_wave.shape
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                ms_wave.float().reshape(b * c, t),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                window=self.window,
                center=True,
                return_complex=True,
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)
            return torch.log(mag).reshape(b, c, mag.shape[-2], mag.shape[-1])

    def forward(self, ms_wave: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self._log_mag(ms_wave)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return self.out(x), feats


class MultiResolutionSpecDiscriminator(nn.Module):
    def __init__(self, resolutions: Tuple[Tuple[int, int], ...] = ((512, 128), (1024, 256), (2048, 512), (4096, 1024))):
        super().__init__()
        self.discriminators = nn.ModuleList([
            SpecSubDiscriminator(n_fft, hop) for n_fft, hop in resolutions
        ])

    def forward(self, ms_wave: torch.Tensor) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        logits, all_feats = [], []
        for d in self.discriminators:
            l, f = d(ms_wave)
            logits.append(l)
            all_feats.append(f)
        return logits, all_feats


def discriminator_hinge_loss(real_logits: List[torch.Tensor], fake_logits: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for r, f in zip(real_logits, fake_logits):
        loss = loss + torch.mean(F.relu(1.0 - r)) + torch.mean(F.relu(1.0 + f))
    return loss / len(real_logits)


def generator_gan_and_fm_loss(
    real_logits: List[torch.Tensor],
    fake_logits: List[torch.Tensor],
    real_feats: List[List[torch.Tensor]],
    fake_feats: List[List[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    adv = 0.0
    fm = 0.0
    for f_log in fake_logits:
        adv = adv + torch.mean(F.relu(1.0 - f_log))
    for r_list, f_list in zip(real_feats, fake_feats):
        for r_f, f_f in zip(r_list, f_list):
            fm = fm + F.l1_loss(f_f, r_f.detach())
    n_d = len(fake_logits)
    n_layers = sum(len(x) for x in real_feats)
    return adv / n_d, fm / max(1, n_layers)