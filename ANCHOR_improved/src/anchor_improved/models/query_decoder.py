"""anchor_improved/models/query_decoder.py — per-pixel query from the native-grid coordinate.

q(x, t*) = MLP[PE(x) + sample(F1, x) + proj(sample(F2_56, x), sample(F2_28, x)) (+ P30 scalar
MLP) + e_time(t*) + e_weather(x, t*)] + q_out; optional global read q <- CrossAttn(q, h, h)
with h = h1 (E1 latents) or h3 (old-style E1/E2 fusion, C04 control). Output emb0 (B, nq, d).

Paper model (S20E2s): dim 16; pos_bands 8 (a 32-value Fourier code); no P30 scalar MLP
(prior_scalar_mlp false: the p30z argument is passed but never read); no time or weather term;
global_read true with h = h1, the 4 E1 latents.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_improved.models.blocks import CrossBlock, fourier_code, sample_map
from anchor_improved.models.temporal import FiLM


class QueryDecoder(nn.Module):
    def __init__(self, cfg, H, W, e1_dim, e2_dim, time_dim, weather_dim, latent_dim):
        super().__init__()
        q = cfg.model.query
        d = int(q.dim)
        self.H, self.W, self.bands = H, W, int(q.pos_bands)
        n = 4 * self.bands + e1_dim
        self.s_proj = None
        if e2_dim:
            self.s_proj = nn.Linear(e2_dim, d)
            n += d
        self.film = FiLM(time_dim, d) if (e2_dim and time_dim and q.time_mode == "film") else None
        self.scalar = None
        if q.prior_scalar_mlp:
            self.scalar = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 16))
            self.scalar_drop = float(q.prior_scalar_dropout)
            n += 16
        self.use_time = bool(time_dim) and q.time_mode == "concat" and bool(q.time_in_query)
        n += time_dim if self.use_time else 0
        n += weather_dim
        self.inp = nn.Linear(n, d)
        self.q_out = nn.Parameter(torch.zeros(d))
        self.net = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.glob = CrossBlock(d, 4 if latent_dim >= 32 else 2, kdim=latent_dim) if (q.global_read and latent_dim) else None

    def forward(self, query, F1, F2, p30z, e_time=None, e_weather=None, h=None):
        rows, cols = query // self.W, query % self.W
        parts = [fourier_code(rows, cols, self.H, self.W, self.bands), sample_map(F1, rows, cols, self.H, self.W)]
        if self.s_proj is not None:
            s = self.s_proj(torch.cat([sample_map(f, rows, cols, self.H, self.W) for f in F2], -1))
            if self.film is not None:
                s = self.film(s, e_time)
            parts.append(s)
        if self.scalar is not None:
            sc = self.scalar(p30z)
            if self.training and self.scalar_drop > 0:
                keep = (torch.rand(sc.shape[:2], device=sc.device) >= self.scalar_drop).float()[..., None]
                sc = sc * keep
            parts.append(sc)
        if self.use_time:
            parts.append(e_time[:, None].expand(-1, query.shape[1], -1))
        if e_weather is not None:
            parts.append(e_weather)
        x = self.net(self.inp(torch.cat(parts, -1)) + self.q_out)
        if self.glob is not None and h is not None:
            x = self.glob(x, h)
        return x
