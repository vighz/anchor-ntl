"""anchor_improved/models/retrieval.py — local read of the K nearest legal observations.

Neighbour token kinds (data.retrieval_kind):
  resid       [delta, dy, dx, dist, dt, quality]          delta = y(x_i) - P30_t*(x_i); km / 5, days / 7
  resid_rawy  resid + raw y(x_i)
  raw         [y, P30, delta, dy, dx, dist] + Fourier position code of x_i (the old 134-wide form)
  t7          resid over target-night + previous nights (dt > 0), space-time ranked
Tokens -> MLP -> d; emb0 cross-attends them (padded neighbours masked) -> emb1;
emb = emb0 + g * (emb1 - emb0), g a learned scalar initialised at gate_init (0).

Paper model (S20E2s): kind resid_rawy (7 token fields), dim 16, 4 heads, gate_init 0; the
K = 32 neighbours are visible pixels of the target night, so dt is always 0 and its input
column is inert; no second prior. Trained gate g: +0.296 / +0.298 / +0.324 (seeds 42 / 43 / 44).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_improved.models.blocks import MHA, fourier_code, mlp

KM_SCALE, DAY_SCALE = 5.0, 7.0


class Retrieval(nn.Module):
    def __init__(self, cfg, kind: str, km_dy: float, km_dx_row, H: int, W: int, pos_bands: int, prior2: bool = False):
        super().__init__()
        r = cfg.model.retrieval
        d = int(r.dim)
        self.kind, self.H, self.W, self.bands = kind, H, W, pos_bands
        n = {"resid": 6, "t7": 6, "resid_rawy": 7, "raw": 6 + 4 * pos_bands}[kind] + int(prior2)
        self.prior2 = prior2
        self.inp = nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, d))
        self.n0, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = MHA(d, int(r.heads))
        self.ff = nn.Sequential(nn.LayerNorm(d), mlp(d))
        self.gate = nn.Parameter(torch.tensor(float(r.gate_init)))
        self.km_dy = km_dy
        self.register_buffer("km_dx_row", torch.as_tensor(km_dx_row, dtype=torch.float32), persistent=False)

    def tokens(self, query, b):
        idx = b["nbr_idx"]
        qr, qc = query // self.W, query % self.W
        nr, nc = idx // self.W, idx % self.W
        dy = (nr - qr[..., None]).float() * self.km_dy
        dx = (nc - qc[..., None]).float() * self.km_dx_row[qr][..., None]
        dist = torch.sqrt(dy * dy + dx * dx)
        geo = torch.stack([dy, dx, dist], -1) / KM_SCALE
        delta = (b["nbr_val"] - b["nbr_p30"])[..., None]
        if self.kind == "raw":
            pe = fourier_code(nr, nc, self.H, self.W, self.bands)
            return torch.cat([b["nbr_val"][..., None], b["nbr_p30"][..., None], delta, geo, pe], -1)
        f = [delta, geo, (b["nbr_dt"] / DAY_SCALE)[..., None], b["nbr_q"][..., None]]
        if self.kind == "resid_rawy":
            f.append(b["nbr_val"][..., None])
        if self.prior2:                                          # PR2: delta to the second prior
            f.append((b["nbr_val"] - b["nbr_p2"])[..., None])
        return torch.cat(f, -1)

    def forward(self, emb0, query, b):
        B, nq, d = emb0.shape
        K = b["nbr_idx"].shape[-1]
        tok = self.inp(self.tokens(query, b)).reshape(B * nq, K, d)
        valid = b["nbr_valid"].reshape(B * nq, K)
        e0 = emb0.reshape(B * nq, 1, d)
        e1 = e0 + self.att(self.n0(e0), self.nk(tok), valid)
        e1 = e1 + self.ff(e1)
        e1 = torch.where(valid.any(-1)[:, None, None], e1, e0)   # no legal neighbour: no correction
        return (e0 + self.gate * (e1 - e0)).reshape(B, nq, d)
