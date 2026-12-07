"""anchor_improved/models/head.py — prior-anchored residual head.

r = Linear(emb), alpha = sigmoid(Linear(emb)), y = P30(x) + alpha * sigma * r, with sigma the
fixed residual scale of the established contract (not learned, not per-pixel uncertainty).
alpha is a trust gate, NOT a probability or confidence interval. alpha_gate=false -> alpha = 1.
anchor="none" (direct ablation): y = direct_base + alpha * sigma * r with a constant base (the
train mean) and sigma the train sd of normalised radiance, so r is a standardised target; the
prior still reaches the model as an input. out["base"] = that constant, so the anomaly term
becomes sum B (sigma r - (t - base))^2 instead of the residual to P30.

Paper model (S20E2s): anchor p30, alpha_gate true, no dual anchor, sigma = 0.03793291002511978
(fixed); data.radiance_norm is "fixed", so there is no rn_train_sd buffer. The same-input
variant (ANCHOR_composite) passes the Last_30 composite through the same p30 argument
(data.prior: last30) and uses sigma = 0.04384031598728761.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PriorAnchoredHead(nn.Module):
    def __init__(self, dim, sigma: float, alpha_gate: bool = True, dual: bool = False, anchor: str = "p30",
                 direct_base: float = 0.0, rnorm_sd: float | None = None):
        super().__init__()
        assert anchor in ("p30", "none")
        self.direct = anchor == "none"
        self.direct_base = float(direct_base)
        self.r = nn.Linear(dim, 1)
        self.a = nn.Linear(dim, 1) if alpha_gate else None
        self.sigma0 = float(sigma)
        # data.radiance_norm = city: r lives in city z units, so its scale follows the current city's
        # radiance sd relative to the training city's (saved buffer, restored by load_state_dict).
        # Training city: factor 1. Fixed norm: no buffer, sigma = sigma0 exactly.
        self.rn_cur_sd = None
        if rnorm_sd is not None:
            self.register_buffer("rn_train_sd", torch.tensor(float(rnorm_sd), dtype=torch.float64))
            self.rn_cur_sd = float(rnorm_sd)
        self.m = None
        if dual:                                   # PR2 dual anchor: m starts at 0.5 everywhere
            self.m = nn.Linear(dim, 1)
            nn.init.zeros_(self.m.weight)
            nn.init.zeros_(self.m.bias)

    @property
    def sigma(self) -> float:
        if self.rn_cur_sd is None:
            return self.sigma0
        return self.sigma0 * self.rn_cur_sd / float(self.rn_train_sd)

    def forward(self, emb, p30, p2=None):
        """p30 = the anchor prior at the queries; p2 = the second prior (dual anchor only).
        Dual: base = p30 + m (p2 - p30); the loss's anomaly term uses out["base"]."""
        r = self.r(emb)
        alpha = torch.sigmoid(self.a(emb)) if self.a is not None else torch.ones_like(r)
        out = {"r": r, "alpha": alpha}
        base = p30
        if self.direct:
            base = torch.full_like(r, self.direct_base)
            out["base"] = base
        if self.m is not None:
            m = torch.sigmoid(self.m(emb))
            base = p30 + m * (p2 - p30)
            out["m"], out["base"] = m, base
        out["y"] = base + alpha * self.sigma * r
        return out
