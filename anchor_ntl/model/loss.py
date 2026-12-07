"""anchor_ntl/model/loss.py — ANCHOR's training objective.

Three terms on the hidden pixels of a batch, each weighted by brightness
B = sigmoid((radiance - 7.0067) / 17.9735) (CMViT's weight; CMViT's global mean and sd):

  recon   = sum B (y - truth)^2 / sum B                       in the normalised (log) space
  anomaly = sum B (sigma*r - (truth - p30))^2 / sum B         keeps the correction honest
  linear  = sum B * 2*Huber_delta(z(y) - z(truth)) / sum B     z = (radiance - 7.0067) / 17.9735

  loss = recon + lambda_anom * anomaly + lin_weight * linear

The log space under-weights errors on bright pixels, where most squared error in radiance
lives; the linear term (CMViT's own loss, Huber beyond ``huber_delta`` z) restores that
weight. lin_weight = 0.02 made it equal to the other two terms on a trained model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

CMVIT_MEAN = 7.00674915313720703        # CMViT's global radiance mean / sd (Columbus)
CMVIT_STD = 17.9735031127929688


@dataclass
class LossConfig:
    lambda_anom: float = 1.0
    lin_weight: float = 0.02
    huber_delta: float = 1.0


def _radiance(x, lmin, lmax):
    return torch.expm1(x * (lmax - lmin) + lmin)


def brightness_weight(truth, lmin, lmax):
    return torch.sigmoid((_radiance(truth, lmin, lmax) - CMVIT_MEAN) / CMVIT_STD)


def linear_z_loss(y, truth, lmin, lmax, huber_delta=1.0):
    """CMViT's sigmoid-weighted squared error in linear z-space (Huber beyond the delta)."""
    zp = (_radiance(y.clamp(-0.05, 1.25), lmin, lmax) - CMVIT_MEAN) / CMVIT_STD
    zt = (_radiance(truth, lmin, lmax) - CMVIT_MEAN) / CMVIT_STD
    B = torch.sigmoid(zt)
    e = 2.0 * F.huber_loss(zp, zt, reduction="none", delta=huber_delta)
    return (B * e).sum() / (B.sum() + 1e-8)


def anchor_loss(out: dict, truth, p30, sigma_anom, lmin, lmax, lc: LossConfig):
    """out = Anchor.decode(...) dict; truth, p30 (B, nq, 1). Returns (loss, parts dict)."""
    y, r = out["y"], out["r"]
    B = brightness_weight(truth, lmin, lmax)
    denom = B.sum() + 1e-8
    recon = (B * (y - truth) ** 2).sum() / denom
    loss, parts = recon, {"recon": recon.detach()}
    if lc.lambda_anom:
        anomaly = (B * (sigma_anom * r - (truth - p30)) ** 2).sum() / denom
        loss = loss + lc.lambda_anom * anomaly
        parts["anomaly"] = anomaly.detach()
    if lc.lin_weight:
        lin = linear_z_loss(y, truth, lmin, lmax, lc.huber_delta)
        loss = loss + lc.lin_weight * lin
        parts["linear"] = lin.detach()
    return loss, parts
