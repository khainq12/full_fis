from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

from channel import Channel


def _even_at_least(x: int, minimum: int = 8) -> int:
    x = max(int(x), int(minimum))
    return x if x % 2 == 0 else x + 1


def ratio2filtersize(x_or_ratio, ratio: float | None = None, channel: str = "AWGN") -> int:
    """
    Convert bandwidth ratio to the number of latent feature channels.

    Supported calls for backward compatibility:
      ratio2filtersize(0.1667)
      ratio2filtersize(image_tensor, 0.1667)
      ratio2filtersize(dummy_batch_tensor, 0.1667)

    The encoder uses two stride-2 stages, so CIFAR-10 32x32 produces an 8x8
    latent grid.  c is chosen so that c*8*8 approximately matches the desired
    number of real channel symbols.  c is forced to be even because Channel
    splits the latent channels into I/Q halves.
    """
    if ratio is None:
        ratio = float(x_or_ratio)
        C, H, W = 3, 32, 32
    else:
        ratio = float(ratio)
        if torch.is_tensor(x_or_ratio):
            shape = tuple(x_or_ratio.shape)
            if len(shape) == 4:
                _, C, H, W = shape
            elif len(shape) == 3:
                C, H, W = shape
            else:
                C, H, W = 3, 32, 32
        elif isinstance(x_or_ratio, (tuple, list)) and len(x_or_ratio) == 3:
            C, H, W = x_or_ratio
        else:
            C, H, W = 3, 32, 32

    H_lat = max(1, int(math.ceil(H / 4)))
    W_lat = max(1, int(math.ceil(W / 4)))
    raw_c = int(round((C * H * W * ratio) / (H_lat * W_lat)))
    return _even_at_least(raw_c, minimum=8)


def power_normalize(z: torch.Tensor, P: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    p = z.pow(2).mean(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
    scale = torch.sqrt(torch.tensor(float(P), device=z.device, dtype=z.dtype) / p)
    return z * scale


class _Encoder(nn.Module):
    """CNN encoder producing a spatial latent tensor [B,c,H/4,W/4]."""

    def __init__(
        self,
        c: int | None = None,
        in_channels: int = 3,
        n_filters: int | None = None,
        P: float = 1.0,
        apply_norm: bool = True,
    ):
        super().__init__()
        if c is None:
            c = n_filters if n_filters is not None else 8
        self.c = _even_at_least(c, minimum=8)
        self.P = float(P)
        self.apply_norm = bool(apply_norm)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2),
            nn.PReLU(),
            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.PReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.Conv2d(128, self.c, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        if self.apply_norm:
            z = power_normalize(z, P=self.P)
        return z


class _Decoder(nn.Module):
    """CNN decoder reconstructing the image from [B,c,H/4,W/4]."""

    def __init__(self, c: int | None = None, out_channels: int = 3, in_features: int | None = None, n_filters: int | None = None):
        super().__init__()
        if c is None:
            c = in_features if in_features is not None else (n_filters if n_filters is not None else 8)
        self.c = _even_at_least(c, minimum=8)
        self.net = nn.Sequential(
            nn.Conv2d(self.c, 128, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.PReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.PReLU(),
            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DeepJSCC(nn.Module):
    """Baseline Deep JSCC model without FIS spatial power allocation."""

    def __init__(
        self,
        c: int | None = None,
        ratio: float = 0.1667,
        input_size: Tuple[int, int, int] = (3, 32, 32),
        in_channels: int = 3,
        out_channels: int = 3,
        P: float = 1.0,
        channel_type: str = "AWGN",
        channel: str | None = None,
        snr: float = 13.0,
        rician_k: float = 4.0,
    ):
        super().__init__()
        if channel is not None:
            channel_type = channel
        if c is None:
            c = ratio2filtersize(input_size, ratio, channel=channel_type)
        self.c = _even_at_least(c, minimum=8)
        self.P = float(P)
        self.eps = 1e-8
        self.encoder = _Encoder(c=self.c, in_channels=in_channels, P=P, apply_norm=False)
        self.decoder = _Decoder(c=self.c, out_channels=out_channels)
        self.channel = Channel(channel_type=channel_type, P=P, snr_db=snr, rician_k=rician_k)

    def change_channel(self, channel_type: str | None = None, snr: float | None = None, rician_k: float | None = None):
        if channel_type is not None:
            self.channel.channel_type = str(channel_type).lower()
        if snr is not None:
            self.channel.change_snr(float(snr))
        if rician_k is not None:
            self.channel.change_rician_k(float(rician_k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        z = power_normalize(z, P=self.P, eps=self.eps)
        y = self.channel(z)
        return self.decoder(y)
