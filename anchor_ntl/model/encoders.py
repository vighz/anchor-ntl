"""anchor_ntl/model/encoders.py — the latent-array encoder (Perceiver / Senseiver).

One class serves both of ANCHOR's encoders:

  * the observation encoder (E1): one token per visible pixel, [value, position code];
  * the prior encoder (E2): one token per grid cell, [prior channels..., position code].

A token set of any size is summarised into a small learned latent array:

    tokens --Linear--> width ``token_width``
    latents (n_latents x latent_width, learned)
    round 1:        latents = CrossAttention(latents <- tokens); n_self x SelfAttention
    rounds 2..R:    the SAME weights again (one shared round, applied R-1 times)

so attention cost is linear in the number of tokens. Round 1 has its own weights and the
later rounds share theirs, as in Perceiver and Senseiver.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_ntl.model.blocks import CrossAttentionBlock, SelfAttentionBlock


class _Round(nn.Module):
    """One read-and-discuss round: a cross-attention read, then self-attention layers."""

    def __init__(self, latent_width, token_width, n_cross_heads, n_self_heads, n_self_layers):
        super().__init__()
        self.read = CrossAttentionBlock(latent_width, token_width, n_cross_heads)
        self.discuss = nn.ModuleList([SelfAttentionBlock(latent_width, n_self_heads)
                                      for _ in range(n_self_layers)])

    def forward(self, latents, tokens):
        latents = self.read(latents, tokens)
        for layer in self.discuss:
            latents = layer(latents)
        return latents


class LatentEncoder(nn.Module):
    def __init__(self, in_width: int, token_width: int = 64, n_latents: int = 4,
                 latent_width: int = 16, n_rounds: int = 3, n_cross_heads: int = 2,
                 n_self_heads: int = 2, n_self_layers: int = 3):
        super().__init__()
        self.n_rounds = int(n_rounds)
        self.token_proj = nn.Linear(in_width, token_width)
        self.latents = nn.Parameter(torch.empty(n_latents, latent_width))
        with torch.no_grad():
            self.latents.normal_(0.0, 0.02).clamp_(-2.0, 2.0)
        self.first_round = _Round(latent_width, token_width, n_cross_heads, n_self_heads,
                                  n_self_layers)
        self.shared_round = (_Round(latent_width, token_width, n_cross_heads, n_self_heads,
                                    n_self_layers) if self.n_rounds > 1 else None)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (B, N, in_width) -> latents (B, n_latents, latent_width)."""
        tokens = self.token_proj(tokens)
        latents = self.latents.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        latents = self.first_round(latents, tokens)
        for _ in range(self.n_rounds - 1):
            latents = self.shared_round(latents, tokens)
        return latents
