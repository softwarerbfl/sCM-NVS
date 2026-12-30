# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from Wan2.1 and NVlabs/rcm for single-device, four-step NVS inference.
"""Wan student with spatial-only RoPE and a fixed TrigFlow schedule."""

import math

import torch
import torch.nn.functional as F
from torch import nn


DIM, HEADS, FFN = 1536, 12, 8960


class Projection(nn.Linear):
    """Rank-32 LoRA with unit scale, evaluated separately to preserve BF16 rounding."""

    def __init__(self, cin, cout):
        super().__init__(cin, cout)
        self.lora_A = nn.Parameter(torch.empty(32, cin))
        self.lora_B = nn.Parameter(torch.empty(cout, 32))

    def forward(self, x):
        return super().forward(x) + F.linear(F.linear(x, self.lora_A), self.lora_B)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(DIM))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def spatial_rope(views, height, width, device):
    # No temporal position is assigned to a view. All cameras share this grid.
    freq = 1.0 / (10000.0 ** (torch.arange(0, 42, 2, device=device).float() / 42))
    rows = torch.arange(height, device=device).repeat_interleave(width)
    cols = torch.arange(width, device=device).repeat(height)
    temporal = torch.zeros(height * width, 22, device=device)
    angles = torch.cat([temporal, rows[:, None] * freq, cols[:, None] * freq], dim=1)
    angles = angles.repeat(views, 1).repeat_interleave(2, dim=-1).unsqueeze(1)
    return angles.cos(), angles.sin()


def rotate(x, rope):
    cos, sin = rope
    f = x.float()
    swapped = torch.stack((-f[..., 1::2], f[..., ::2]), dim=-1).flatten(-2)
    return (f * cos + swapped * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = Projection(DIM, DIM)
        self.k = Projection(DIM, DIM)
        self.v = Projection(DIM, DIM)
        self.o = Projection(DIM, DIM)
        self.norm_q = RMSNorm()
        self.norm_k = RMSNorm()

    def forward(self, x, context, rope=None):
        shape = x.size(0), -1, HEADS, DIM // HEADS
        q = self.norm_q(self.q(x)).view(shape)
        k = self.norm_k(self.k(context)).view(shape)
        v = self.v(context).view(shape)
        if rope is not None:
            q, k = rotate(q, rope), rotate(k, rope)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return self.o(out.transpose(1, 2).flatten(2))


def norm(x):
    return F.layer_norm(x.float(), (DIM,), eps=1e-6).to(x.dtype)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.modulation = nn.Parameter(torch.empty(1, 6, DIM))
        self.self_attn = Attention()
        self.norm3 = nn.LayerNorm(DIM, eps=1e-6)
        self.cross_attn = Attention()
        self.ffn = nn.Sequential(
            Projection(DIM, FFN), nn.GELU(approximate="tanh"), Projection(FFN, DIM)
        )

    def forward(self, x, time, context, rope):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = (
            self.modulation.unsqueeze(1) + time
        ).unbind(2)
        z = (norm(x).float() * (1 + scale) + shift).to(x.dtype)
        x = (x + self.self_attn(z, z, rope) * gate).to(x.dtype)
        x = x + self.cross_attn(self.norm3(x.float()).to(x.dtype), context)
        z = (norm(x).float() * (1 + scale_ff) + shift_ff).to(x.dtype)
        return (x + self.ffn(z.float()) * gate_ff).to(x.dtype)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.modulation = nn.Parameter(torch.empty(1, 2, DIM))
        self.head = nn.Linear(DIM, 2 * 2 * 16)

    def forward(self, x, time):
        shift, scale = (self.modulation.unsqueeze(1) + time.unsqueeze(2)).unbind(2)
        return self.head(norm(x) * (1 + scale) + shift)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Linear(420 * 2 * 2, DIM)
        self.text_embedding = nn.Sequential(
            nn.Linear(4096, DIM), nn.GELU(approximate="tanh"), nn.Linear(DIM, DIM)
        )
        self.time_embedding = nn.Sequential(nn.Linear(256, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, 6 * DIM))
        self.blocks = nn.ModuleList(Block() for _ in range(30))
        self.head = Head()

    def set_precision(self):
        # The checkpoint stores BF16 weights. The reference computes these layers in FP32.
        self.time_embedding.float()
        self.time_projection.float()
        self.head.float()
        for block in self.blocks:
            block.norm3.float()
            block.ffn.float()

    def forward(self, x, timestep, condition, context, rope):
        batch, _, views, height, width = x.shape
        h, w = height // 2, width // 2
        x = torch.cat([x, condition], dim=1).view(batch, 420, views, h, 2, w, 2)
        x = x.permute(0, 2, 3, 5, 1, 4, 6).reshape(batch, views * h * w, -1)
        x = self.patch_embedding(x)
        t = timestep.expand(batch, views).reshape(-1).double()
        phase = torch.outer(t, torch.pow(10000, -torch.arange(128, device=t.device).double() / 128))
        time = self.time_embedding(torch.cat([phase.cos(), phase.sin()], dim=1).float())
        # Each view uses the same time. Broadcast over tokens instead of
        # materializing a 6 x 1536 modulation vector at every patch.
        modulation = self.time_projection(time).view(batch, views, 6, DIM)[:, :1]
        for block in self.blocks:
            x = block(x, modulation, context, rope)
        x = self.head(x, time.view(batch, views, DIM)[:, :1])
        x = x.view(batch, views, h, w, 2, 2, 16)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(batch, 16, views, height, width)

    def sample(self, condition, context, seed):
        batch, _, views, h, w = condition.shape
        device = condition.device
        generator = torch.Generator(device=device).manual_seed(seed)

        def noise():
            return torch.randn((batch, 16, views, h, w), generator=generator, device=device)

        x = noise()
        times = torch.tensor([math.atan(80.0), 1.3, 1.0, 0.6], device=device, dtype=torch.float64)
        rope = spatial_rope(views, h // 2, w // 2, device)
        context = self.text_embedding(context)
        for i, boundary in enumerate(times):
            # Convert TrigFlow time to the rectified-flow input and time scale.
            t = boundary.float().double().view(1, 1, 1, 1, 1)
            factor = 1 / (t.cos() + t.sin())
            ratio = t.sin() / (t.cos() + t.sin())
            x = x.float()
            time = (1000 * ratio).view(1, 1).bfloat16()
            velocity = self((x * factor).bfloat16(), time, condition, context, rope)
            clean = factor * x - ratio * velocity.float()
            if i + 1 < len(times):
                next_t = times[i + 1]
                x = next_t.cos() * clean + next_t.sin() * noise()
        return clean[:, :, -1:].float()
