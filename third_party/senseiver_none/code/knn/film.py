"""knn/film.py

Feature-wise linear modulation (FiLM) for the kNN-prior decoders (DATA-AGNOSTIC —
a pure ``nn.Module``, works on every dataset in this repo).

FiLM generalises the scalar ``gate`` (``ŷ = p + α(x)·r``) into full conditioning:
instead of one scalar per query, a small context vector ``c`` produces a per-channel
scale ``γ(c)`` and shift ``β(c)`` that modulate a hidden activation ``h``:

    FiLM(h, c) = (1 + γ(c)) ⊙ h + β(c)

The ``1 +`` and the **zero-initialised last layers** make FiLM the identity map at
init (``γ = 0``, ``β = 0`` ⇒ output ``= h``), so a decoder that inserts FiLM starts
numerically identical to its un-conditioned parent and can only diverge as it learns
— the same "safe fallback" philosophy as the gate's ``α = sigmoid(0) = 0.5`` init.
"""
import torch
import torch.nn as nn


class FiLM(nn.Module):
    """Per-query FiLM generator. ``c`` -> (γ, β), each shaped like ``h``'s last dim.

    Args:
        n_ctx:  width of the context vector ``c``.
        width:  channel width of the activation ``h`` to modulate.
        hidden: hidden width of the γ/β MLPs (default ``2*width``).
    """

    def __init__(self, n_ctx: int, width: int, hidden: int = None):
        super().__init__()
        if n_ctx < 1:
            raise ValueError(f"FiLM needs a non-empty context (n_ctx={n_ctx})")
        hidden = int(hidden or 2 * width)
        self.gamma = nn.Sequential(nn.Linear(n_ctx, hidden), nn.GELU(),
                                   nn.Linear(hidden, width))
        self.beta = nn.Sequential(nn.Linear(n_ctx, hidden), nn.GELU(),
                                  nn.Linear(hidden, width))
        # identity at init: γ = β = 0  ->  FiLM(h, c) = (1 + 0)·h + 0 = h
        for mlp in (self.gamma, self.beta):
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def forward(self, h, c):
        # h: (..., width), c: (..., n_ctx) broadcast over the leading dims of h
        return (1.0 + self.gamma(c)) * h + self.beta(c)
