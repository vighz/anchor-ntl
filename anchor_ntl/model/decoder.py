"""anchor_ntl/model/decoder.py — ANCHOR's per-pixel decoder.

Every hidden pixel is decoded independently, as one query:

  1. QUESTION  q = [position code (128) | reserved zeros (4) | f_p embedding (16) | learned (16)]
       f_p = 5 local prior features (p30, 3x3 mean, 3x3 sd, gradient magnitude, p_std30),
       standardised, through a small MLP whose last layer starts at zero. In training each
       query's f_p is zeroed with probability ``prior_dropout``.
       The 4 reserved channels are always zero. They are the slots of the four "helper
       statistics" that ANCHOR switched off (RESULTS Table 1g: no effect). They stay in the
       question only because the trained LayerNorms normalise over all 164 channels, so
       removing them would change the trained model's outputs; a model trained from scratch
       can set ``reserved_query_channels: 0``.
  2. GLOBAL READ   emb0 = CrossAttentionBlock(q <- fused night summary h3)
  3. LOCAL READ    the pixel's K nearest visible pixels as tokens
                   [value, p30, value - p30, position code, dy, dx, dist] (134 -> 64),
                   emb1 = CrossAttentionBlock(emb0 <- its K tokens)
                   emb  = emb0 + g * (emb1 - emb0),   g = one learned scalar, starts at 0
  4. HEAD          r = Linear(emb),  alpha = sigmoid(Linear(emb)) (starts at 0.5)
                   y = p30 + alpha * sigma * r        (residual head; sigma is fixed)
                   or y = r                          (``residual_head: false``)

All values are in the model's normalised space (log1p, then min-max to [0, 1]).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_ntl.model.blocks import CrossAttentionBlock

N_GEO = 3                       # dy, dx, dist (each / GEO_SCALE px)
GEO_SCALE = 32.0
N_TOKEN_VALUES = 3              # value, p30, value - p30


class PixelDecoder(nn.Module):
    def __init__(self, pos_width=128, latent_width=16, n_prior_features=5, fp_width=16,
                 query_width=16, reserved_query_channels=4, global_heads=1, retrieval_k=32,
                 token_width=64, local_heads=1, sigma_anom=1.0, prior_dropout=0.3,
                 residual_head=True):
        super().__init__()
        self.n_reserved = int(reserved_query_channels)
        self.n_fp = int(n_prior_features)
        self.retrieval_k = int(retrieval_k)
        self.sigma_anom = float(sigma_anom)
        self.prior_dropout = float(prior_dropout)
        self.residual_head = bool(residual_head)

        if self.n_fp:
            self.fp_mlp = nn.Sequential(nn.Linear(self.n_fp, 2 * fp_width), nn.GELU(),
                                        nn.Linear(2 * fp_width, fp_width))
            nn.init.zeros_(self.fp_mlp[-1].weight)        # f_p contributes nothing at start
            nn.init.zeros_(self.fp_mlp[-1].bias)
        self.query_vector = nn.Parameter(torch.empty(1, query_width))
        with torch.no_grad():
            self.query_vector.normal_(0.0, 0.02).clamp_(-2.0, 2.0)
        width = pos_width + self.n_reserved + (fp_width if self.n_fp else 0) + query_width
        self.width = width

        self.global_read = CrossAttentionBlock(width, latent_width, global_heads)
        if self.retrieval_k:
            self.token_proj = nn.Linear(N_TOKEN_VALUES + pos_width + N_GEO, token_width)
            self.local_read = CrossAttentionBlock(width, token_width, local_heads)
            self.retrieval_gate = nn.Parameter(torch.zeros(1))
        self.head = nn.Linear(width, 1)
        self.trust_gate = nn.Linear(width, 1)
        nn.init.zeros_(self.trust_gate.weight)            # alpha = sigmoid(0) = 0.5 at start
        nn.init.zeros_(self.trust_gate.bias)

    def question(self, query_pos, prior_features):
        b, nq, _ = query_pos.shape
        parts = [query_pos]
        if self.n_reserved:
            parts.append(query_pos.new_zeros(b, nq, self.n_reserved))
        if self.n_fp:
            fp = prior_features
            if self.training and self.prior_dropout > 0:
                keep = torch.rand(fp.shape[:-1], device=fp.device) >= self.prior_dropout
                fp = fp * keep.to(fp.dtype).unsqueeze(-1)
            parts.append(self.fp_mlp(fp))
        parts.append(self.query_vector.expand(b, nq, -1))
        return torch.cat(parts, dim=-1)

    def forward(self, latent, query_pos, prior_features, p30, tokens=None):
        """latent (B, L, D); query_pos (B, nq, pos); prior_features (B, nq, n_fp) or None;
        p30 (B, nq, 1); tokens (B, nq, K, 134) or None.
        Returns {'y', 'r', 'alpha'}, each (B, nq, 1)."""
        emb = self.global_read(self.question(query_pos, prior_features), latent)
        if self.retrieval_k:
            b, nq, d = emb.shape
            tok = self.token_proj(tokens.reshape(b * nq, tokens.shape[-2], tokens.shape[-1]))
            emb1 = self.local_read(emb.reshape(b * nq, 1, d), tok).reshape(b, nq, d)
            emb = emb + self.retrieval_gate * (emb1 - emb)
        r = self.head(emb)
        alpha = torch.sigmoid(self.trust_gate(emb))
        y = p30 + alpha * self.sigma_anom * r if self.residual_head else r
        return {"y": y, "r": r, "alpha": alpha}
