"""anchor_improved/models/e2_auxiliary.py — E2, the independent spatial auxiliary encoder.

Input A (B, C_aux, 224, 224): standardised channels from the feature manifest (P30 and its
history statistics, OSM, population, AlphaEarth...). Optionally the 64 raw AlphaEarth bands are
first reduced by a trainable 1x1 projection (64 -> k) — `aef_projection`.

  stem      Conv3x3(C, c1) - GELU - Conv3x3/2 (c2) - GELU - Conv3x3/2 (d)  224 -> 56   (c1, c2 = stem_channels, default 32, 48)
  level 56  shifted-window blocks (window 7)                                   -> F2_56
  merge     Conv2x2/2                                                          56 -> 28
  level 28  shifted-window blocks (window 7)                                   -> F2_28
  latent    (C04 control only) L learned latents cross-attend F2_28 -> h2 (B, L, dl)

The decoder reads F2 at each query pixel (bilinear, pixel-centre convention); no 224^2 prior is
squeezed into a global bottleneck in the preferred model.

Paper model (S20E2s): one input channel (the standardised P30 map); stem_channels [8, 16];
dim 16; pyramid [56, 28] with swin_layers 1, so each level has a single block and its windows
are NOT shifted; global_latent false (no E2 latents, no E1-E2 fusion); aef_projection 0.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_improved.models.blocks import CrossBlock, SelfBlock, swin_stack


class E2Auxiliary(nn.Module):
    def __init__(self, cfg, n_in: int, aef_idx=None, aef_proj: int = 0):
        super().__init__()
        e = cfg.model.e2
        d = int(e.dim)
        self.d, self.levels = d, list(e.pyramid)
        self.aef_idx = aef_idx
        self.proj = None
        if aef_proj and aef_idx is not None and len(aef_idx):
            self.proj = nn.Conv2d(len(aef_idx), aef_proj, 1)
            keep = [i for i in range(n_in) if i not in set(aef_idx)]
            self.register_buffer("keep_idx", torch.as_tensor(keep, dtype=torch.long), persistent=False)
            self.register_buffer("aef_t", torch.as_tensor(list(aef_idx), dtype=torch.long), persistent=False)
            n_in = len(keep) + aef_proj
        c1, c2 = (int(c) for c in e.get("stem_channels", [32, 48]))   # S-series E2: narrow stem (e.g. [8, 16])
        self.stem = nn.Sequential(nn.Conv2d(n_in, c1, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(c2, d, 3, stride=2, padding=1))
        self.n56 = nn.LayerNorm(d)
        self.b56 = swin_stack(d, int(e.heads), int(e.window), int(e.swin_layers)) if 56 in self.levels else nn.ModuleList()
        self.merge = nn.Conv2d(d, d, 2, stride=2)
        self.n28 = nn.LayerNorm(d)
        self.b28 = swin_stack(d, int(e.heads), int(e.window), int(e.swin_layers))
        self.latents = None
        if e.global_latent:
            dl = int(e.global_latent_dim)
            self.latents = nn.Parameter(torch.randn(1, int(e.global_latent_count), dl) * 0.02)
            self.lat_in = CrossBlock(dl, 2, kdim=d)
            self.lat_self = SelfBlock(dl, 2)

    def out_dim(self):
        return self.d * len(self.levels)

    def forward(self, A):
        if self.proj is not None:
            A = torch.cat([A[:, self.keep_idx], self.proj(A[:, self.aef_t])], 1)
        x = self.stem(A).permute(0, 2, 3, 1)               # (B, 56, 56, d)
        x = self.n56(x)
        for b in self.b56:
            x = b(x)
        maps = {}
        if 56 in self.levels:
            maps[56] = x.permute(0, 3, 1, 2).contiguous()
        y = self.merge(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        y = self.n28(y)
        for b in self.b28:
            y = b(y)
        maps[28] = y.permute(0, 3, 1, 2).contiguous()
        h2 = None
        if self.latents is not None:
            B = A.shape[0]
            h2 = self.lat_self(self.lat_in(self.latents.expand(B, -1, -1), y.reshape(B, -1, self.d)))
        return [maps[l] for l in self.levels], h2
