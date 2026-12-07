"""anchor_ntl/methods/anchor_variants.py — ANCHOR variants for zero-shot transfer (2026-10-14).

All variants keep the ANCHOR recipe (p30_ep200__attention: dual encoder, attention fusion,
200 epochs, min-val-loss checkpoint, Columbus-only training) and change ONE thing.

1. scene_norm (retrained). Before anything enters the network, every night t is put on a
   canonical brightness scale computed CAUSALLY from that night's prior only:
       m_t = mean_x p30_t(x),  s_t = std_x p30_t(x)          (Columbus log1p+minmax space)
       v' = M0 + S0 * (v - m_t) / s_t      for the radiance field and p30
       p_std' = p_std * S0 / s_t
   with (M0, S0) = the mean of (m_t, s_t) over Columbus training nights (so Columbus inputs
   barely move). Predictions are mapped back with the inverse. The standardisers and
   sigma_anom are refit in the transformed space and cached under this project. Goal: absolute
   city brightness never reaches the network (instance normalisation, cf. RevIN).

2. pp_scale (retrained). The residual head y = p30 + alpha * sigma_anom * r uses ONE global
   sigma_anom fitted on Columbus. Here it is scaled per pixel by the local prior variability:
       y = p30 + alpha * sigma_anom * g(x) * r,   g(x) = clip(p_std30(x) / mean_train(p_std30), 0.1, 5)
   (the anomaly-supervision target uses the same g, via last_r). No new parameters; g == 1
   everywhere reproduces ANCHOR exactly.

3. dist_match (inference only, existing checkpoints). The city-level analogue of 1 without
   retraining: v' = mu_col + sd_col * (v - mu_city) / sd_city with log-space mean/sd of finite
   train-window pixels; inverse on the output.

4. self-calibration (inference only, any model): see track_a_zeroshot.selfcal_predictor.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from anchor_ntl.config import PROJ, WORKSPACE

VARIANT_STD = PROJ / "data_products" / "variant_std"
SCENE_CONST = PROJ / "frozen" / "scene_norm_constants.json"
PPS_FLOOR, PPS_CAP = 0.1, 5.0
for _p in (WORKSPACE / "fusion-prior-ablation-ntl", WORKSPACE / "exogenous-prior-senseiver-ntl",
           WORKSPACE / "dual-encoder-senseiver-ntl", WORKSPACE / "conditional-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ── per-frame affine transforms of the normalised field ───────────────────────────────
def scene_stats(pm):
    flat = pm.reshape(pm.shape[0], -1).astype(np.float64)
    return flat.mean(1), flat.std(1) + 1e-6


def scene_affine(pm, consts):
    """(a_t, b_t) with v' = a_t + b_t * v, from each night's own p30 (causal)."""
    m, s = scene_stats(pm)
    b = consts["S0"] / s
    a = consts["M0"] - b * m
    return a.astype(np.float32), b.astype(np.float32)


def city_affine(field, pm, train_idx, ref):
    """dist_match: one (a, b) for the whole city, mapping its finite train-window log-space
    distribution onto the reference (Columbus) one."""
    d, mk = field["data"], field["mask"]
    v = np.concatenate([d[t][mk[t]] for t in train_idx[:: max(1, len(train_idx) // 400)]])
    mu, sd = float(v.mean()), float(v.std())
    b = ref["sd"] / sd
    a = ref["mu"] - b * mu
    T = pm.shape[0]
    return np.full(T, a, np.float32), np.full(T, b, np.float32), dict(mu=mu, sd=sd)


def apply_affine(field, pm, ps, a, b):
    """Transformed copies; unavailable pixels stay 0 (the mask governs them)."""
    A, B = a[:, None, None], b[:, None, None]
    data = np.where(field["mask"], A + B * field["data"], 0.0).astype(np.float32)
    f2 = dict(field, data=data)
    return f2, (A + B * pm).astype(np.float32), (B * ps).astype(np.float32)


def invert(pred, t, a, b):
    return (np.asarray(pred, np.float32) - a[t]) / b[t]


def columbus_scene_constants(pm, train_idx):
    m, s = scene_stats(pm[train_idx])
    c = dict(M0=float(m.mean()), S0=float(s.mean()), n_train_frames=int(len(train_idx)),
             definition="mean over Columbus train nights of per-night mean/std of strict p30 "
                        "(Columbus log1p+minmax space)")
    return c


# ── per-pixel residual scale (decoder mixin) ──────────────────────────────────────────
class _PerPixelScaleMixin:
    """Rescales the residual the wrapped decoder adds to p30 by g(x) from p_std30.
    out - p30 = alpha*sigma*r  =>  out' = p30 + g*(out - p30); gradients flow through alpha."""

    def forward(self, x, coords, prior):
        out = super().forward(x, coords, prior)
        n = self.n_prior
        p_raw = prior[..., n:n + 1]
        pstd = prior[..., 0:1] * self._pps_sd + self._pps_mu       # de-standardise col 0
        g = (pstd / self._pps_ref).clamp(PPS_FLOOR, PPS_CAP)
        self.last_r = self.last_r * g
        self.last_g = g.detach()
        return p_raw + g * (out - p_raw)


def attach_pp_scale(decoder, mu, sd, ref):
    cls = type(decoder)
    decoder.__class__ = type(f"PPScale{cls.__name__}", (_PerPixelScaleMixin, cls), {})
    decoder._pps_mu, decoder._pps_sd, decoder._pps_ref = float(mu), float(sd), float(ref)
    return decoder


def variant_model_class():
    from retr_model import RetrievalSenseiver

    class AnchorVariantSenseiver(RetrievalSenseiver):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            h = self.hparams
            if str(getattr(h, "anchor_variant", "none")) == "pp_scale":
                attach_pp_scale(self.decoder_1, h.pps_mu, h.pps_sd, h.pps_ref)
                print(f"[AnchorVariant] pp_scale: g = clip(p_std30/{h.pps_ref:.5f}, "
                      f"{PPS_FLOOR}, {PPS_CAP})", flush=True)
    return AnchorVariantSenseiver


def variant_loader_class():
    from dyn_loader import DynLoader

    class VariantDynLoader(DynLoader):
        def __init__(self, data_config):
            super().__init__(data_config)
            v = str(data_config.get("anchor_variant", "none"))
            data_config["anchor_variant"] = v
            if v == "pp_scale":
                tr = self.train_ind.numpy()
                ref = float(self.p_std[tr].mean())
                data_config["pps_mu"] = float(self.stat_mean[0])
                data_config["pps_sd"] = float(self.stat_std[0])
                data_config["pps_ref"] = ref
                print(f"[VariantDynLoader] pp_scale constants mu={self.stat_mean[0]:.5f} "
                      f"sd={self.stat_std[0]:.5f} ref(mean train p_std30)={ref:.5f}", flush=True)
    return VariantDynLoader


def install_scene_norm_columbus_training():
    """Redirect the Columbus data sources to their scene-normalised versions for TRAINING,
    and the strict standardiser caches to this project (refit in the new space)."""
    import paths  # noqa: F401
    import columbus_data
    import priors
    import strict_priors
    import de_loader
    field = columbus_data.load_field()
    pm, ps, tier = strict_priors.build_strict_stats(verbose=False)
    split = json.loads((WORKSPACE / "fusion-prior-ablation-ntl" / "data" / "cmvit_split.json").read_text())
    tr = np.asarray(split["train"]["idx"], np.int64)
    consts = columbus_scene_constants(pm, tr)
    SCENE_CONST.parent.mkdir(parents=True, exist_ok=True)
    if SCENE_CONST.exists():
        old = json.loads(SCENE_CONST.read_text())
        assert abs(old["M0"] - consts["M0"]) < 1e-9 and abs(old["S0"] - consts["S0"]) < 1e-9
    else:
        SCENE_CONST.write_text(json.dumps(consts, indent=2))
    a, b = scene_affine(pm, consts)
    f2, pm2, ps2 = apply_affine(field, pm, ps, a, b)
    columbus_data.load_field = lambda rebuild=False: f2
    strict_priors.build_strict_stats = lambda *x, **k: (pm2, ps2, tier)
    priors.build_recent_stats = lambda *x, **k: (pm2, ps2)
    d = VARIANT_STD / "scene_norm"
    d.mkdir(parents=True, exist_ok=True)
    de_loader.DATA = d
    print(f"[scene_norm] M0={consts['M0']:.5f} S0={consts['S0']:.5f}; "
          f"standardiser caches -> {d}", flush=True)
    return consts
