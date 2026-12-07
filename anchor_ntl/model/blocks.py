"""anchor_ntl/model/blocks.py — the Perceiver building blocks ANCHOR is made of.

Every attention step in ANCHOR is one of two pre-norm Transformer blocks:

    CrossAttentionBlock(q, kv):   x = q + Attention(LayerNorm(q), LayerNorm(kv))
                                  x = x + MLP(x)
    SelfAttentionBlock(x):        x = x + Attention(LayerNorm(x), same)
                                  x = x + MLP(x)

with MLP(x) = Linear(GELU(Linear(LayerNorm(x)))), all widths equal to the query width.
Attention is ``torch.nn.MultiheadAttention`` (batch_first), so parameter names and numerics
are exactly those of the Senseiver code the published checkpoints were trained with
(senseiver/model.py). Dropout is 0 everywhere in ANCHOR and is not exposed.

``fourier_positions`` is the fixed positional code every token and every pixel query carries.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def fourier_positions(height: int, width: int, n_bands: int) -> torch.Tensor:
    """(height*width, 4*n_bands) Fourier code of every grid cell, row-major.

    Coordinates are linspace(-1, 1) per axis; frequencies are linspace(1, size/2, n_bands)
    per axis (up to the grid's Nyquist rate). Channel order: [sin(row), sin(col), cos(row),
    cos(col)], each block n_bands wide. Identical to Senseiver's ``PositionalEncoder``.
    """
    rows = torch.linspace(-1, 1, steps=height)
    cols = torch.linspace(-1, 1, steps=width)
    pos = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), dim=2)        # (H, W, 2)
    grids = [pos[..., i:i + 1] * torch.linspace(1.0, size / 2.0, n_bands)[None, ...]
             for i, size in enumerate((height, width))]
    enc = torch.cat([torch.sin(math.pi * g) for g in grids]
                    + [torch.cos(math.pi * g) for g in grids], dim=-1)
    return enc.reshape(height * width, -1).float()


class MLP(nn.Sequential):
    """LayerNorm -> Linear -> GELU -> Linear, width preserved."""

    def __init__(self, width: int):
        super().__init__(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                         nn.Linear(width, width))


class _Attention(nn.Module):
    """Multi-head attention with pre-LayerNorm on queries and keys/values."""

    def __init__(self, q_width: int, kv_width: int, n_heads: int, shared_norm: bool):
        super().__init__()
        if shared_norm:                               # self-attention: one norm for both
            self.norm = nn.LayerNorm(q_width)
        else:
            self.q_norm = nn.LayerNorm(q_width)
            self.kv_norm = nn.LayerNorm(kv_width)
        self.attention = nn.MultiheadAttention(embed_dim=q_width, num_heads=n_heads,
                                               kdim=kv_width, vdim=kv_width, dropout=0.0,
                                               batch_first=True)

    def forward(self, q, kv=None, attn_mask=None):
        if kv is None:
            q = kv = self.norm(q)
        else:
            q, kv = self.q_norm(q), self.kv_norm(kv)
        return self.attention(q, kv, kv, attn_mask=attn_mask)[0]


class CrossAttentionBlock(nn.Module):
    """Queries read from a key/value set, then an MLP; both steps residual."""

    def __init__(self, q_width: int, kv_width: int, n_heads: int, use_mlp: bool = True):
        super().__init__()
        self.attn = _Attention(q_width, kv_width, n_heads, shared_norm=False)
        self.mlp = MLP(q_width) if use_mlp else None       # use_mlp=False: attention step only

    def forward(self, q, kv, attn_mask=None):
        x = self.attn(q, kv, attn_mask=attn_mask) + q
        return x if self.mlp is None else self.mlp(x) + x


class SelfAttentionBlock(nn.Module):
    """A set attends to itself, then an MLP; both steps residual."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.attn = _Attention(width, width, n_heads, shared_norm=True)
        self.mlp = MLP(width)

    def forward(self, x):
        x = self.attn(x) + x
        return self.mlp(x) + x
