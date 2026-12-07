"""anchor_improved/models/temporal.py — target-date and weather embeddings.

e_time(t*) = MLP(calendar features of the local acquisition date) -> time_dim; the same
embedding conditions E1's temporal pooling query (T02) and the decoder query (T01). FiLM
(T05) modulates the sampled E2 feature: s' = (1 + gamma) * s + beta, (gamma, beta) = MLP(e_time),
initialised to the identity.

Not used by the paper model (S20E2s): time_features is [] and there are no weather features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TimeEmbed(nn.Module):
    def __init__(self, n_in, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, f):
        return self.net(f)


class FiLM(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.net = nn.Linear(cond_dim, 2 * feat_dim)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, s, cond):                 # s (B, nq, F), cond (B, Dc)
        g, b = self.net(cond)[:, None].chunk(2, -1)
        return (1 + g) * s + b


class WeatherEmbed(nn.Module):
    """Small MLP over per-query weather/QA covariates (+ availability flag) -> weather_dim."""

    def __init__(self, n_in, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, w):
        return self.net(w)
