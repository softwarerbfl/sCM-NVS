# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from Wan2.1 and NVlabs/rcm for single-frame inference with a LoCON decoder.
"""The independent-frame path of the Wan VAE, including eight spatial adapters."""

import torch
import torch.nn.functional as F
from torch import nn


class FrameConv(nn.Conv3d):
    """A causal Wan convolution on a single frame with no temporal context."""

    def __init__(self, cin, cout, kernel=3, *, locon=False):
        super().__init__(cin, cout, kernel)
        p = kernel // 2
        self.pad = (p, p, p, p, 2 * p, 0)
        if locon:
            self.locon_A = nn.Parameter(torch.empty(8, cin, 1, 1, 1))
            self.locon_B = nn.Parameter(torch.empty(cout, 8, 1, 3, 3))

    def forward(self, x):
        base = super().forward(F.pad(x, self.pad))
        if not hasattr(self, "locon_A"):
            return base
        delta = F.conv3d(x, self.locon_A)
        return base + F.conv3d(delta, self.locon_B, padding=(0, 1, 1))


class SpatialAdapter(nn.Conv2d):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, 3, padding=1)
        self.locon_A = nn.Parameter(torch.empty(8, cin, 1, 1))
        self.locon_B = nn.Parameter(torch.empty(cout, 8, 3, 3))

    def forward(self, x):
        base = super().forward(x)
        delta = F.conv2d(x, self.locon_A)
        # Keep the small spatial residual reproducible across cuDNN autotuning runs.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            return base + F.conv2d(delta, self.locon_B, padding=1)


class ChannelNorm(nn.Module):
    def __init__(self, channels, spatial_dims=3):
        super().__init__()
        self.scale = channels**0.5
        self.gamma = nn.Parameter(torch.empty(channels, *([1] * spatial_dims)))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Resample(nn.Module):
    def __init__(self, channels, *, up, locon=False):
        super().__init__()
        if up:
            conv = (
                SpatialAdapter(channels, channels // 2)
                if locon
                else nn.Conv2d(channels, channels // 2, 3, padding=1)
            )
            self.resample = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest-exact"), conv)
        else:
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(channels, channels, 3, stride=2)
            )

    def forward(self, x):
        return self.resample(x.squeeze(2)).unsqueeze(2)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, *, locon=False):
        super().__init__()
        self.residual = nn.Sequential(
            ChannelNorm(cin),
            nn.SiLU(),
            FrameConv(cin, cout, locon=locon),
            ChannelNorm(cout),
            nn.SiLU(),
            nn.Identity(),
            FrameConv(cout, cout, locon=locon),
        )
        self.shortcut = FrameConv(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = ChannelNorm(channels, spatial_dims=2)
        self.to_qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, _, h, w = x.shape
        qkv = self.to_qkv(self.norm(x.squeeze(2)))
        q, k, v = qkv.view(b, 1, 3 * c, h * w).transpose(2, 3).contiguous().chunk(3, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(out.squeeze(1).transpose(1, 2).reshape(b, c, h, w)).unsqueeze(2)


def middle_block():
    return nn.Sequential(ResidualBlock(384, 384), Attention(384), ResidualBlock(384, 384))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = FrameConv(3, 96)
        layers = []
        channels = 96
        for i, out in enumerate((96, 192, 384, 384)):
            layers.extend([ResidualBlock(channels, out), ResidualBlock(out, out)])
            if i < 3:
                layers.append(Resample(out, up=False))
            channels = out
        self.downsamples = nn.Sequential(*layers)
        self.middle = middle_block()
        self.head = nn.Sequential(ChannelNorm(384), nn.SiLU(), FrameConv(384, 32))

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = FrameConv(16, 384)
        self.middle = middle_block()
        layers = []
        channels = 384
        for i, out in enumerate((384, 384, 192, 96)):
            for _ in range(3):
                layers.append(ResidualBlock(channels, out, locon=i == 3))
                channels = out
            if i < 3:
                layers.append(Resample(out, up=True, locon=i == 2))
                channels //= 2
        self.upsamples = nn.Sequential(*layers)
        self.head = nn.Sequential(ChannelNorm(96), nn.SiLU(), FrameConv(96, 3, locon=True))

    def forward(self, z):
        return self.head(self.upsamples(self.middle(self.conv1(z))))


class FrameVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.conv1 = FrameConv(32, 32, 1)
        self.conv2 = FrameConv(16, 16, 1)
        self.decoder = Decoder()

    @staticmethod
    def _scale(x):
        mean = x.new_tensor(
            [
                -0.7571,
                -0.7089,
                -0.9113,
                0.1075,
                -0.1745,
                0.9653,
                -0.1517,
                1.5508,
                0.4134,
                -0.0715,
                0.5517,
                -0.3632,
                -0.1922,
                -0.9497,
                0.2503,
                -0.2921,
            ]
        )
        std = x.new_tensor(
            [
                2.8184,
                1.4541,
                2.3275,
                2.6558,
                1.2196,
                1.7708,
                2.6052,
                2.0743,
                3.2687,
                2.1526,
                2.8652,
                1.5579,
                1.6382,
                1.1253,
                2.8251,
                1.9160,
            ]
        )
        return mean.view(1, 16, 1, 1, 1), (1.0 / std).view(1, 16, 1, 1, 1)

    def encode(self, x):
        mean, inv_std = self._scale(x)
        mu = self.conv1(self.encoder(x)).chunk(2, dim=1)[0]
        return (mu - mean) * inv_std

    def decode(self, z):
        mean, inv_std = self._scale(z)
        return self.decoder(self.conv2(z / inv_std + mean))
