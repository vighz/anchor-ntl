"""anchor_improved/models/e1_dynamic.py — E1, the mask-aware T-night spatiotemporal encoder.

Input: vals, masks (B, T, H, W) (missing = mask 0; values there are ignored), day offsets
(B, T), optional per-frame calendar (B, T, 4), target-time embedding (B, Dt), P30 map (for the
optional observed-residual channel), early-concat static channels (C06).

  1. masked patch embedding (p x p, dim d), shared across nights:
       token = W_v (v*m) * p^2 / max(count, 1) + W_m m + w_c * coverage  (+ W_x static)
     an all-missing patch gets a learned missing token instead (no value path);
     'conv2ch' = the plain 2-channel (v*m, m) projection, as a control.
  2. + night embedding: Fourier(day offset) [+ frame calendar] -> d.
  3. temporal_first: per patch, temporal self-attention over the T dated tokens + a learned
     always-valid null token (all-missing nights are masked as keys), then target-time pooling
     (learned query [+ W e_time(t*)] cross-attends the dated tokens) -> (B, h, w, d);
     then shifted-window spatial attention.
     spatial_first: shifted-window blocks per night first, then the temporal stage.
  4. optional global latent h1: L learned latents cross-attend the h*w spatial tokens.
Output F1 (B, d, h, w), h1 (B, L, dl) or None.

Paper model (S20E2s): patch_embed masked, patch 4, dim 16; e1_residual_input true (value and
residual channels); one early-concat channel, the standardised P30 map, added through W_x;
pos_embed sincos (a fixed table, no parameters); time_query false and frame_calendar false, so
the day-offset Fourier embedding is the only temporal metadata; order temporal_first with 1
temporal block and 2 Swin blocks (window 7, shifts 0 then 3); 4 latents of width 16 -> h1.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from anchor_improved.models.blocks import CrossBlock, SelfBlock, swin_stack


def offset_code(off, n=8):
    """Fourier code of day offsets (B, T) -> (B, T, 2n), periods from 2 to 256 days."""
    f = 2 * math.pi / (2.0 ** torch.arange(1, n + 1, device=off.device, dtype=torch.float32))
    a = off[..., None].float() * f
    return torch.cat([a.sin(), a.cos(), ], -1)


def sincos_2d(d, n):
    """Fixed 2D sin-cos position table (1, n*n, d) as in MAE: half the channels code the row,
    half the column, each with d/4 frequencies 1/10000^(k/(d/4))."""
    assert d % 4 == 0, "sincos position table needs dim divisible by 4"
    q = d // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float64) / q))
    g = torch.arange(n, dtype=torch.float64)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    def code(pos):
        a = pos.reshape(-1)[:, None] * omega[None]
        return torch.cat([a.sin(), a.cos()], 1)
    return torch.cat([code(gy), code(gx)], 1).float()[None]


class MaskedPatchEmbed(nn.Module):
    def __init__(self, patch, dim, n_value_ch, n_static_ch=0, kind="masked"):
        super().__init__()
        self.p, self.kind = patch, kind
        pp = patch * patch
        self.wv = nn.Linear(n_value_ch * pp, dim)
        self.wm = nn.Linear(pp, dim, bias=False)
        self.wc = nn.Linear(1, dim, bias=False)
        self.wx = nn.Linear(n_static_ch * pp, dim, bias=False) if n_static_ch else None
        self.missing = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.missing, std=0.02)
        self.norm = nn.LayerNorm(dim)

    def _patches(self, x):                       # (N, C, H, W) -> (N, h*w, C*p*p)
        N, C, H, W = x.shape
        p = self.p
        return x.view(N, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(N, (H // p) * (W // p), C * p * p)

    def forward(self, values, mask, static=None):
        """values (N, Cv, H, W) already multiplied by mask; mask (N, 1, H, W);
        static (N, Cs, H, W) or None. Returns tokens (N, h*w, d), count (N, h*w)."""
        pv, pm = self._patches(values), self._patches(mask)
        count = pm.sum(-1)
        cov = count / pm.shape[-1]
        if self.kind == "masked":
            tok = self.wv(pv) * (pm.shape[-1] / count.clamp(min=1.0))[..., None] + self.wm(pm) + self.wc(cov[..., None])
            if self.wx is not None:
                tok = tok + self.wx(self._patches(static))
            miss = self.missing.expand_as(tok)
            if self.wx is not None:
                miss = miss + self.wx(self._patches(static))
            tok = torch.where((count > 0)[..., None], tok, miss)
        else:                                    # conv2ch control: plain linear of (v*m, m)
            tok = self.wv(pv) + self.wm(pm)
            if self.wx is not None:
                tok = tok + self.wx(self._patches(static))
        return self.norm(tok), count


class E1Dynamic(nn.Module):
    def __init__(self, cfg, T: int, residual_input: bool, n_static: int, time_dim: int, n_priors: int = 1):
        super().__init__()
        e = cfg.model.e1
        self.T, self.p, self.d = T, int(e.patch_size), int(e.dim)
        self.order = e.order
        self.residual = residual_input
        d = self.d
        self.embed = MaskedPatchEmbed(self.p, d, 1 + n_priors if residual_input else 1, n_static, e.patch_embed)
        self.hw = 224 // self.p
        if e.get("pos_embed", "learned") == "sincos":            # fixed 2D sin-cos table (MAE / CMViT), 0 params
            self.register_buffer("pos", sincos_2d(d, self.hw), persistent=False)
        else:
            self.pos = nn.Parameter(torch.zeros(1, self.hw * self.hw, d))
            nn.init.trunc_normal_(self.pos, std=0.02)
        self.off = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Linear(d, d))
        self.frame_cal = nn.Linear(4, d) if e.frame_calendar else None
        self.temporal = nn.ModuleList([SelfBlock(d, int(e.temporal_heads)) for _ in range(int(e.temporal_layers))]) \
            if T > 1 else nn.ModuleList()
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.pool_q = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.null, std=0.02)
        nn.init.normal_(self.pool_q, std=0.02)
        self.time_q = nn.Linear(time_dim, d) if (e.time_query and time_dim) else None
        self.pool = CrossBlock(d, int(e.temporal_heads)) if T > 1 else None
        self.spatial = swin_stack(d, int(e.spatial_heads), int(e.spatial_window), int(e.spatial_layers))
        self.out_norm = nn.LayerNorm(d)
        L = int(e.latent_count)
        self.latents = None
        if L:
            dl = int(e.latent_dim)
            self.latents = nn.Parameter(torch.randn(1, L, dl) * 0.02)
            self.lat_in = CrossBlock(dl, 2 if dl <= 16 else 4, kdim=d)
            self.lat_self = SelfBlock(dl, 2 if dl <= 16 else 4)

    def _spatial(self, x, blocks):               # x (N, hw, d)
        N = x.shape[0]
        x = x.view(N, self.hw, self.hw, self.d)
        for b in blocks:
            x = b(x)
        return x.view(N, self.hw * self.hw, self.d)

    def forward(self, vals, masks, offsets, p30map=None, static=None, e_time=None, frame_cal=None, p2map=None):
        B, T, H, W = vals.shape
        m = masks.reshape(B * T, 1, H, W)
        v = vals.reshape(B * T, 1, H, W) * m
        if self.residual:
            r = (vals - p30map[:, None]) * masks
            v = torch.cat([v, r.reshape(B * T, 1, H, W)], 1)
            if p2map is not None:                               # PR2: residual to the second prior
                r2 = (vals - p2map[:, None]) * masks
                v = torch.cat([v, r2.reshape(B * T, 1, H, W)], 1)
        st = None
        if static is not None:
            st = static[:, None].expand(B, T, *static.shape[1:]).reshape(B * T, *static.shape[1:])
        tok, count = self.embed(v, m, st)                       # (B*T, N, d), (B*T, N)
        N = tok.shape[1]
        tok = tok + self.pos
        ne = self.off(offset_code(offsets))                     # (B, T, d)
        if self.frame_cal is not None:
            ne = ne + self.frame_cal(frame_cal)
        tok = tok.view(B, T, N, self.d) + ne[:, :, None]
        valid = (count.view(B, T, N) > 0)
        if self.order == "spatial_first":
            tok = self._spatial(tok.reshape(B * T, N, self.d), self.spatial).view(B, T, N, self.d)
        if T > 1:
            x = tok.permute(0, 2, 1, 3).reshape(B * N, T, self.d)
            km = valid.permute(0, 2, 1).reshape(B * N, T)
            x = torch.cat([self.null.expand(B * N, 1, self.d), x], 1)
            km = torch.cat([torch.ones(B * N, 1, dtype=torch.bool, device=x.device), km], 1)
            for blk in self.temporal:
                x = blk(x, km)
            q = self.pool_q.expand(B, N, self.d)
            if self.time_q is not None:
                q = q + self.time_q(e_time)[:, None]
            f = self.pool(q.reshape(B * N, 1, self.d), x, km).view(B, N, self.d)
        else:
            f = tok[:, 0]
        if self.order == "temporal_first":
            f = self._spatial(f, self.spatial)
        f = self.out_norm(f)
        F1 = f.view(B, self.hw, self.hw, self.d).permute(0, 3, 1, 2).contiguous()
        h1 = None
        if self.latents is not None:
            h1 = self.lat_self(self.lat_in(self.latents.expand(B, -1, -1), f))
        return F1, h1, valid
