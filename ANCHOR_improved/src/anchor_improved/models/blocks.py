"""anchor_improved/models/blocks.py — attention building blocks (PyTorch SDPA).

  MHA            multi-head attention with an optional boolean key mask (True = attend);
                 rows whose keys are all masked return zeros instead of NaN
  SelfBlock      pre-LN transformer block (self-attention + MLP)
  CrossBlock     pre-LN cross-attention block (queries attend to a key/value set) + MLP
  SwinBlock      (shifted-)window self-attention on a (B, H, W, C) map with relative
                 position bias (Liu et al. 2021); no global H*W x H*W attention
  fourier_code   Fourier position code of pixel-centre coordinates in [-1, 1]
  sample_map     bilinear read of a (B, C, h, w) map at native-grid pixel centres

Paper model (S20E2s) uses MHA, SelfBlock, CrossBlock, SwinBlock (window 7, 4 heads, width 16),
fourier_code (8 bands) and sample_map.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MHA(nn.Module):
    def __init__(self, dim, heads, kdim=None):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(kdim or dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x, kv, key_mask=None, bias=None):
        """x (B, Nq, D), kv (B, Nk, Dk), key_mask (B, Nk) bool, bias (B|1, h, Nq, Nk)."""
        B, Nq, D = x.shape
        Nk = kv.shape[1]
        q = self.q(x).view(B, Nq, self.h, D // self.h).transpose(1, 2)
        k, v = self.kv(kv).view(B, Nk, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        mask = None
        empty = None
        if key_mask is not None:
            empty = ~key_mask.any(-1)                                   # (B,)
            km = key_mask | empty[:, None]                              # avoid all -inf rows
            mask = torch.zeros(B, 1, 1, Nk, device=x.device, dtype=q.dtype)
            mask = mask.masked_fill(~km[:, None, None, :], float("-inf"))
        if bias is not None:
            mask = bias if mask is None else mask + bias
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = self.o(o.transpose(1, 2).reshape(B, Nq, D))
        if empty is not None and bool(empty.any()):
            o = o.masked_fill(empty[:, None, None], 0.0)
        return o


def mlp(dim, hidden=None, out=None):
    hidden = hidden or 2 * dim
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out or dim))


class SelfBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.att, self.n2, self.ff = nn.LayerNorm(dim), MHA(dim, heads), nn.LayerNorm(dim), mlp(dim)

    def forward(self, x, key_mask=None):
        h = self.n1(x)
        x = x + self.att(h, h, key_mask)
        return x + self.ff(self.n2(x))


class CrossBlock(nn.Module):
    def __init__(self, dim, heads, kdim=None, ff=True):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(dim), nn.LayerNorm(kdim or dim)
        self.att = MHA(dim, heads, kdim)
        self.ff = (nn.Sequential(nn.LayerNorm(dim), mlp(dim))) if ff else None

    def forward(self, x, kv, key_mask=None):
        x = x + self.att(self.nq(x), self.nk(kv), key_mask)
        return x + self.ff(x) if self.ff is not None else x


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, window, shift):
        super().__init__()
        self.ws, self.shift, self.h = window, shift, heads
        self.n1, self.att, self.n2, self.ff = nn.LayerNorm(dim), MHA(dim, heads), nn.LayerNorm(dim), mlp(dim)
        self.rel = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        r = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + window - 1
        self.register_buffer("rel_idx", r[..., 0] * (2 * window - 1) + r[..., 1], persistent=False)
        self._mask_cache = {}

    def _shift_mask(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._mask_cache:
            img = torch.zeros(H, W, device=device)
            s, ws, cnt = self.shift, self.ws, 0
            for hs in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                for wsl in (slice(0, -ws), slice(-ws, -s), slice(-s, None)):
                    img[hs, wsl] = cnt
                    cnt += 1
            win = img.view(H // ws, ws, W // ws, ws).permute(0, 2, 1, 3).reshape(-1, ws * ws)
            diff = win[:, None, :] != win[:, :, None]
            self._mask_cache[key] = torch.zeros(diff.shape, device=device).masked_fill(diff, float("-inf"))
        return self._mask_cache[key]                                   # (nW, N, N)

    def forward(self, x):
        B, H, W, C = x.shape
        ws = self.ws
        h = self.n1(x)
        if self.shift and H > ws:
            h = torch.roll(h, (-self.shift, -self.shift), (1, 2))
        nW = (H // ws) * (W // ws)
        win = h.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B * nW, ws * ws, C)
        bias = self.rel[self.rel_idx].permute(2, 0, 1)[None]          # (1, h, N, N)
        if self.shift and H > ws:
            bias = (bias + self._shift_mask(H, W, x.device)[:, None]).repeat(B, 1, 1, 1)
        o = self.att(win, win, bias=bias.to(win.dtype))
        o = o.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        if self.shift and H > ws:
            o = torch.roll(o, (self.shift, self.shift), (1, 2))
        x = x + o
        return x + self.ff(self.n2(x))


def swin_stack(dim, heads, window, n):
    return nn.ModuleList([SwinBlock(dim, heads, window, (window // 2) if i % 2 else 0) for i in range(n)])


def fourier_code(rows, cols, H, W, bands):
    """rows, cols (...,) long/float pixel indices -> (..., 4 * bands) sin/cos code of the
    pixel-centre coordinates in [-1, 1]."""
    y = (rows.float() + 0.5) / H * 2 - 1
    x = (cols.float() + 0.5) / W * 2 - 1
    f = (2.0 ** torch.arange(bands, device=rows.device, dtype=torch.float32)) * math.pi / 2
    a = torch.cat([y[..., None] * f, x[..., None] * f], -1)
    return torch.cat([a.sin(), a.cos()], -1)


def sample_map(fmap, rows, cols, H, W):
    """Bilinear read of fmap (B, C, h, w) at native pixel centres (rows, cols (B, nq)).
    Pixel-centre convention: native pixel r maps to normalised (r + 0.5) / H * 2 - 1 with
    align_corners=False, so map cell j (of h) has its centre exactly at (j + 0.5) / h * 2 - 1
    (tests/test_sample_spatial_orientation.py)."""
    gy = (rows.float() + 0.5) / H * 2 - 1
    gx = (cols.float() + 0.5) / W * 2 - 1
    grid = torch.stack([gx, gy], -1)[:, None]                       # (B, 1, nq, 2): x first
    out = F.grid_sample(fmap, grid.to(fmap.dtype), mode="bilinear", padding_mode="border", align_corners=False)
    return out[:, :, 0].transpose(1, 2)                             # (B, nq, C)
