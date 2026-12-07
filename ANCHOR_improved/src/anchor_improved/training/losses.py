"""anchor_improved/training/losses.py — configurable training objective for the loss wave.

With every extension key at its default (``EXT_DEFAULTS``) the objective IS the established
anchor_ntl.model.loss.anchor_loss (called directly, bit-identical), so earlier configs are
unaffected. The extension terms (reports/loss/PLAN.md; research: reports/"Loss functions for
NTL reconstruction.md"), all on the hidden queried pixels, y / truth in normalised log units,
L(x) = expm1(x (lmax - lmin) + lmin) the radiance (nW cm^-2 sr^-1), Y = 1 + L:

  recon   (weight recon_w)    sum B (y - t)^2 / sum B, B = sigmoid((L(t) - 7.0067) / 17.9735)
  anomaly (lambda_anom)       sum B (sigma r - (t - base))^2 / sum B
  linear  (lin_weight)        sum Bl e(z_p - z_t) / sum Bl, z = (L - 7.0067) / 17.9735,
                              e = 2 Huber_delta (lin_kind=huber, established) or e = d^2 (mse,
                              CMViT's published loss form); Bl = sigmoid(z_t) or 1 (lin_bweight)
  tweedie (tweedie_w, p)      mean unit Tweedie deviance d_p(Y_t, Y_p), log link Y_p = exp(eta)
  boxcox  (boxcox_w, lambda)  sum B (g(Y_p) - g(Y_t))^2 / sum B, g(v) = (v^lambda - 1) / lambda
  nse     (nse_w)             mean over nights of SSE_n / (SST_n + eps) in linear radiance
                              = mean(1 - R2_COD per night): the per-case R2 objective

Predictions entering linear-space terms are clamped to y in [-0.05, 1.25] (as the established
linear term) so a transient blow-up cannot produce inf.

Paper model (S20E2s): every extension key is at its default, so the objective is exactly
anchor_ntl.model.loss.anchor_loss.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

from anchor_improved.paths import use_anchor_ntl

use_anchor_ntl()
from anchor_ntl.model.loss import CMVIT_MEAN, CMVIT_STD, LossConfig, anchor_loss  # noqa: E402

EXT_DEFAULTS = {"recon_w": 1.0, "lin_kind": "huber", "lin_bweight": "sigmoid", "tweedie_w": 0.0,
                "tweedie_p": 1.5, "boxcox_w": 0.0, "boxcox_lambda": 0.5, "nse_w": 0.0}
Y_LO, Y_HI = -0.05, 1.25
NSE_VAR_FLOOR = 0.01          # nW^2: per-pixel variance floor in the nse denominator


@dataclass
class ExtLossConfig:
    lambda_anom: float = 1.0
    lin_weight: float = 0.02
    huber_delta: float = 1.0
    recon_w: float = 1.0
    lin_kind: str = "huber"
    lin_bweight: str = "sigmoid"
    tweedie_w: float = 0.0
    tweedie_p: float = 1.5
    boxcox_w: float = 0.0
    boxcox_lambda: float = 0.5
    nse_w: float = 0.0

    @classmethod
    def from_cfg(cls, d) -> "ExtLossConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(dict(d)) - names
        if unknown:
            raise ValueError(f"unknown loss keys {sorted(unknown)}")
        lc = cls(**{k: v for k, v in dict(d).items()})
        assert lc.lin_kind in ("huber", "mse"), lc.lin_kind
        assert lc.lin_bweight in ("sigmoid", "none"), lc.lin_bweight
        assert 0.0 <= lc.tweedie_p <= 2.0, lc.tweedie_p
        assert 0.0 < lc.boxcox_lambda <= 1.0, lc.boxcox_lambda
        return lc

    def established(self) -> bool:
        return all(getattr(self, k) == v for k, v in EXT_DEFAULTS.items())

    def base(self) -> LossConfig:
        return LossConfig(lambda_anom=self.lambda_anom, lin_weight=self.lin_weight, huber_delta=self.huber_delta)


def _logY(x, lmin, lmax):
    """log(1 + L) of normalised x (the network's native log space)."""
    return x * (lmax - lmin) + lmin


def _bweight(truth, lmin, lmax):
    return torch.sigmoid((torch.expm1(_logY(truth, lmin, lmax)) - CMVIT_MEAN) / CMVIT_STD)


def tweedie_unit_deviance(yt, eta, p: float):
    """Unit Tweedie deviance d_p(yt, mu), mu = exp(eta) > 0, yt >= 0 (here yt = 1 + L >= 1).
    Zero at mu = yt, convex in eta; p = 0 Gaussian, 1 Poisson, 2 Gamma."""
    mu = torch.exp(eta)
    if p == 0.0:
        return (yt - mu) ** 2
    if p == 1.0:
        return 2.0 * (torch.xlogy(yt, yt) - yt * eta - (yt - mu))
    if p == 2.0:
        return 2.0 * (eta - torch.log(yt) + yt / mu - 1.0)
    a, b = 1.0 - p, 2.0 - p
    return 2.0 * (yt ** b / (a * b) - yt * torch.exp(a * eta) / a + torch.exp(b * eta) / b)


def boxcox(v, lam: float):
    return (v ** lam - 1.0) / lam


def loss_terms(out: dict, truth, base, sigma, lmin, lmax, lc: ExtLossConfig) -> dict:
    """Unweighted value of every term the config can use (only the active ones, plus recon /
    anomaly). truth, base, out["y"], out["r"]: (nights, nq, 1)."""
    y, r = out["y"], out["r"]
    B = _bweight(truth, lmin, lmax)
    den = B.sum() + 1e-8
    t = {"recon": (B * (y - truth) ** 2).sum() / den,
         "anomaly": (B * (sigma * r - (truth - base)) ** 2).sum() / den}
    yc = y.clamp(Y_LO, Y_HI)
    eta_p, eta_t = _logY(yc, lmin, lmax), _logY(truth, lmin, lmax)
    if lc.lin_weight:
        zp = (torch.expm1(eta_p) - CMVIT_MEAN) / CMVIT_STD
        zt = (torch.expm1(eta_t) - CMVIT_MEAN) / CMVIT_STD
        e = (2.0 * F.huber_loss(zp, zt, reduction="none", delta=lc.huber_delta) if lc.lin_kind == "huber"
             else (zp - zt) ** 2)
        Bl = torch.sigmoid(zt) if lc.lin_bweight == "sigmoid" else torch.ones_like(zt)
        t["linear"] = (Bl * e).sum() / (Bl.sum() + 1e-8)
    if lc.tweedie_w:
        t["tweedie"] = tweedie_unit_deviance(torch.exp(eta_t), eta_p, float(lc.tweedie_p)).mean()
    if lc.boxcox_w:
        g = boxcox(torch.exp(eta_p), lc.boxcox_lambda) - boxcox(torch.exp(eta_t), lc.boxcox_lambda)
        t["boxcox"] = (B * g ** 2).sum() / den
    if lc.nse_w:
        Lp, Lt = torch.expm1(eta_p), torch.expm1(eta_t)
        sse = ((Lp - Lt) ** 2).sum(dim=(1, 2))
        sst = ((Lt - Lt.mean(dim=(1, 2), keepdim=True)) ** 2).sum(dim=(1, 2))
        t["nse"] = (sse / (sst + NSE_VAR_FLOOR * Lt.shape[1])).mean()
    return t


WEIGHT = {"recon": "recon_w", "anomaly": "lambda_anom", "linear": "lin_weight", "tweedie": "tweedie_w",
          "boxcox": "boxcox_w", "nse": "nse_w"}


def objective(out: dict, truth, base, sigma, lmin, lmax, lc: ExtLossConfig):
    """(loss, parts). Established config -> anchor_ntl's anchor_loss itself."""
    if lc.established():
        return anchor_loss(out, truth, base, sigma, lmin, lmax, lc.base())
    t = loss_terms(out, truth, base, sigma, lmin, lmax, lc)
    loss = sum(float(getattr(lc, WEIGHT[k])) * v for k, v in t.items() if getattr(lc, WEIGHT[k]))
    return loss, {k: v.detach() for k, v in t.items()}
