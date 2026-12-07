"""anchor_improved/models/fusion.py — dense E1 <- E2 cross-attention (N8, `e2.dense_fusion: deform`).

Every F1 token (query, 56 x 56 grid) reads the F2 pyramid (keys / values, levels 56 and 28) by
multi-scale deformable attention (Zhu et al. 2021, Deformable DETR): per head and per level, the
query predicts P sampling offsets around its own position and P attention weights (softmax over
levels x points); values are read bilinearly at those points.

    F1' = F1 + W_o sum_{l,p} a_{lp}(q) V_l(ref(q) + d_{lp}(q))       then F1' += FFN(LN(F1'))

Offsets are in pixels of each level (initialised to the usual rays of radius 1..P around the
reference); the output projection and the last FFN layer are zero-initialised, so at the start
F1' = F1 exactly and the arm begins as its parent. The E1 latents h1 are computed inside E1
from the unfused tokens; only the F1 map read by the decoder is fused.

Not used by the paper model (S20E2s): e2.dense_fusion is "none".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_improved.models.blocks import mlp


def ref_points(h, w, device):
    """Token centres of an h x w grid in grid_sample's [-1, 1] (x = column, y = row)."""
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 - 1
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([xx, yy], -1).view(h * w, 2)


class DeformFusion(nn.Module):
    def __init__(self, dim, levels, heads=4, points=4):
        super().__init__()
        assert dim % heads == 0
        self.d, self.h, self.L, self.P = dim, heads, len(levels), points
        self.levels = list(levels)
        self.nq, self.nv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.off = nn.Linear(dim, heads * self.L * points * 2)
        self.att = nn.Linear(dim, heads * self.L * points)
        self.val = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.nf, self.ff = nn.LayerNorm(dim), mlp(dim)
        nn.init.zeros_(self.off.weight)
        th = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        g = torch.stack([th.cos(), th.sin()], -1)
        g = g / g.abs().max(-1, keepdim=True)[0]                       # (h, 2) unit ray per head
        g = g[:, None, None, :].repeat(1, self.L, points, 1)
        g = g * torch.arange(1, points + 1, dtype=torch.float32)[None, None, :, None]
        with torch.no_grad():
            self.off.bias.copy_(g.reshape(-1))
        nn.init.zeros_(self.att.weight)
        nn.init.zeros_(self.att.bias)
        for lin in (self.out, self.ff[-1]):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, F1, F2):
        """F1 (B, d, h, w); F2 list of (B, d, s, s) in self.levels order. Returns fused F1."""
        B, d, h, w = F1.shape
        N, H, L, P, dh = h * w, self.h, self.L, self.P, d // self.h
        q = F1.flatten(2).transpose(1, 2)                                # (B, N, d)
        qn = self.nq(q)
        off = self.off(qn).view(B, N, H, L, P, 2)
        a = self.att(qn).view(B, N, H, L * P).softmax(-1)
        ref = ref_points(h, w, F1.device)[None, :, None, None, :]        # (1, N, 1, 1, 2)
        samples = []
        for l, (fm, s) in enumerate(zip(F2, self.levels)):
            assert fm.shape[-1] == s
            v = self.val(self.nv(fm.permute(0, 2, 3, 1)))                # (B, s, s, d)
            v = v.view(B, s, s, H, dh).permute(0, 3, 4, 1, 2).reshape(B * H, dh, s, s)
            loc = ref + off[:, :, :, l] * (2.0 / s)                      # (B, N, H, P, 2)
            loc = loc.permute(0, 2, 1, 3, 4).reshape(B * H, N, P, 2)
            samples.append(F.grid_sample(v, loc, mode="bilinear", padding_mode="zeros", align_corners=False))
        sm = torch.cat(samples, -1)                                      # (B*H, dh, N, L*P)
        a = a.permute(0, 2, 1, 3).reshape(B * H, 1, N, L * P)
        o = (sm * a).sum(-1).view(B, H, dh, N).permute(0, 3, 1, 2).reshape(B, N, d)
        x = q + self.out(o)
        x = x + self.ff(self.nf(x))
        return x.transpose(1, 2).reshape(B, d, h, w)
