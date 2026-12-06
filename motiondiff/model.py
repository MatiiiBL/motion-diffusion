"""Compact MDM-style denoiser: a transformer encoder over frames that predicts
the clean motion x0 from x_t, conditioned on timestep and action label."""
from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class MotionDenoiser(nn.Module):
    def __init__(self, feat_dim: int, n_actions: int, max_len: int = 196, d_model: int = 256,
                 n_layers: int = 4, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_actions = n_actions
        self.inp = nn.Linear(feat_dim, d_model)
        self.out = nn.Linear(d_model, feat_dim)
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d_model) * 0.02)
        self.time = nn.Sequential(SinusoidalEmbedding(d_model), nn.Linear(d_model, d_model),
                                  nn.SiLU(), nn.Linear(d_model, d_model))
        # index n_actions is the "null" label used for classifier-free guidance
        self.action = nn.Embedding(n_actions + 1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = (self.time(t) + self.action(y))[:, None]
        h = torch.cat([cond, self.inp(x)], dim=1) + self.pos[:, : x.shape[1] + 1]
        return self.out(self.encoder(h)[:, 1:])
