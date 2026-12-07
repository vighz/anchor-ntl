"""dual-encoder-senseiver-ntl/strict_priors.py

**Strictly-prior** prior bank: the same 30-observation per-pixel window as
``conditional-senseiver-ntl/priors.build_recent_stats``, but over observations at frames
**< t** instead of **<= t**.

Why this exists (see results/phase0/PHASE0_LEAKAGE_AUDIT.md): the shipped bank updates its
ring buffer with frame ``t`` BEFORE writing ``p_mean[t]``, so at every pixel that is clear at
``t`` -- exactly the pixels the evaluation scores -- the anchor carries 1/30 = 3.3% weight on
the target, worth ~3.1% of MAE. This module writes BEFORE updating, so frame ``t`` can never
enter its own window.

Everything downstream follows automatically: ``p_std30`` is computed from the same window,
and the decoder's ``f_p`` block (p30, mean3x3, std3x3, |grad p30|, p_std30) is derived from
these two rasters, so the whole prior stream becomes strict.

FALLBACK LADDER (no NaNs are ever emitted)
-----------------------------------------
A pixel can have **zero** clear observations strictly before ``t`` (only possible very early
in the record). Tiers, recorded per (t, pixel) in ``fallback_tier``:

  tier 0 -- ``cnt >= 1``: the strict window mean / std. (``std = 0`` when ``cnt == 1``, which
            is the correct dispersion of a single observation, not a fallback.)
  tier 1 -- ``cnt == 0`` but the frame has tier-0 pixels: substitute that frame's **spatial
            mean over its tier-0 pixels** (scene-level climatology at time t). Still strictly
            prior -- it is built only from other pixels' pre-t observations.
  tier 2 -- ``cnt == 0`` and the frame has no tier-0 pixel at all (only ``t = 0``):
            substitute 0.0 in normalised space.

Tier frequency is reported by ``audit()`` for all frames and, separately, for the pixels the
evaluation actually scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import paths                                              # noqa: F401  sys.path wiring
import columbus_data                                      # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
WINDOW = 30


def _paths(window=WINDOW):
    return (DATA_DIR / f"p_mean{window}_strict.npy",
            DATA_DIR / f"p_std{window}_strict.npy",
            DATA_DIR / f"fallback_tier{window}_strict.npy")


def build_strict_stats(window=WINDOW, rebuild=False, verbose=True):
    """(p_mean, p_std, fallback_tier), each (T,H,W); the stats use obs at frames < t only.

    Identical running-sum / ring-buffer machinery to the shipped builder -- the ONLY change
    is that the per-frame write happens BEFORE the buffer update.
    """
    mpath, spath, fpath = _paths(window)
    if mpath.exists() and spath.exists() and fpath.exists() and not rebuild:
        return np.load(mpath), np.load(spath), np.load(fpath)

    f = columbus_data.load_field()
    data, mask = f["data"], f["mask"]
    T, H, W = data.shape
    P = H * W

    buf = np.zeros((P, window), np.float32)
    ptr = np.zeros(P, np.int64)
    cnt = np.zeros(P, np.int64)
    S = np.zeros(P, np.float64)
    Q = np.zeros(P, np.float64)

    p_mean = np.zeros((T, P), np.float32)
    p_std = np.zeros((T, P), np.float32)
    tier = np.zeros((T, P), np.uint8)
    rows = np.arange(P)

    for t in range(T):
        # ── WRITE FIRST: frame t is not yet in the buffer ⇒ window is strictly < t ──
        c = np.maximum(cnt, 1)
        mean_t = S / c
        var_t = np.maximum(Q / c - mean_t ** 2, 0.0)
        seen = cnt > 0
        m_row = np.where(seen, mean_t, np.nan)
        s_row = np.where(seen, np.sqrt(var_t), np.nan)
        if seen.any():                                    # tier 1: scene mean over tier-0 px
            fb_m = float(np.nanmean(m_row)); fb_s = float(np.nanmean(s_row))
            tier[t] = np.where(seen, 0, 1).astype(np.uint8)
        else:                                             # tier 2: nothing prior exists at all
            fb_m = fb_s = 0.0
            tier[t] = 2
        p_mean[t] = np.where(seen, m_row, fb_m).astype(np.float32)
        p_std[t] = np.where(seen, s_row, fb_s).astype(np.float32)

        # ── then fold frame t in, for use by t+1 onwards ──
        m = mask[t].reshape(-1)
        idx = rows[m]
        if idx.size:
            v = data[t].reshape(-1)[idx].astype(np.float64)
            slot = ptr[idx]
            full = cnt[idx] == window
            old = buf[idx, slot]
            S[idx] += v - np.where(full, old, 0.0)
            Q[idx] += v * v - np.where(full, old.astype(np.float64) ** 2, 0.0)
            buf[idx, slot] = v.astype(np.float32)
            ptr[idx] = (slot + 1) % window
            cnt[idx] = np.minimum(cnt[idx] + 1, window)
        if verbose and (t % 800 == 0 or t == T - 1):
            print(f"  [strict] {t + 1}/{T} frames", flush=True)

    p_mean = p_mean.reshape(T, H, W); p_std = p_std.reshape(T, H, W)
    tier = tier.reshape(T, H, W)
    assert np.isfinite(p_mean).all() and np.isfinite(p_std).all(), "strict bank emitted NaN"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(mpath, p_mean); np.save(spath, p_std); np.save(fpath, tier)
    if verbose:
        print(f"[strict] cached -> {DATA_DIR}", flush=True)
    return p_mean, p_std, tier


def audit(window=WINDOW):
    """Verify strictness + report fallback-tier frequency overall and at SCORED pixels."""
    import priors as inclusive_bank
    f = columbus_data.load_field()
    data, mask, year, meta = f["data"], f["mask"], f["year"], f["meta"]
    T = data.shape[0]
    pm_s, ps_s, tier = build_strict_stats(window, verbose=False)
    pm_i, _ = inclusive_bank.build_recent_stats(window, verbose=False)
    flat_i = pm_i.reshape(T, -1); flat_s = pm_s.reshape(T, -1)
    mflat = mask.reshape(T, -1); dflat = data.reshape(T, -1)
    tflat = tier.reshape(T, -1)

    # (1) strictness proof: recompute both windows for probe pixels on 2024 test frames
    rng = np.random.default_rng(0)
    _, test_idx = columbus_data.split_indices(year, "paper_year")
    frames = rng.choice(test_idx, size=min(40, test_idx.size), replace=False)
    hit_exc = hit_inc = n = 0
    for t in frames:
        t = int(t)
        avail = np.where(mflat[t])[0]
        pix = rng.choice(avail, size=min(120, avail.size), replace=False)
        for p in pix:
            col = dflat[:, p]; mc = mflat[:, p]
            oe = np.where(mc[:t])[0]
            oi = np.where(mc[:t + 1])[0]
            if oe.size < window or oi.size < window:
                continue
            got = float(flat_s[t, p])
            hit_exc += abs(got - float(col[oe[-window:]].mean())) < 1e-6
            hit_inc += abs(got - float(col[oi[-window:]].mean())) < 1e-6
            n += 1

    # (2) fallback frequency, overall and at scored (clear-at-t, 2024-test) pixels
    scored = np.concatenate([tflat[int(t)][mflat[int(t)]] for t in test_idx])
    overall = tflat.reshape(-1)
    # (3) anchor-level accuracy at scored pixels, both banks
    inc_err, str_err = [], []
    for t in frames:
        t = int(t)
        avail = np.where(mflat[t])[0]
        pix = rng.choice(avail, size=min(1500, avail.size), replace=False)
        gt = columbus_data.norm_to_radiance(dflat[t, pix], meta)
        inc_err.append(np.abs(columbus_data.norm_to_radiance(flat_i[t, pix], meta) - gt))
        str_err.append(np.abs(columbus_data.norm_to_radiance(flat_s[t, pix], meta) - gt))
    inc_err = np.concatenate(inc_err); str_err = np.concatenate(str_err)

    return dict(
        n_probe=int(n), matches_exclusive=int(hit_exc), matches_inclusive=int(hit_inc),
        verdict=("STRICT (< t) confirmed" if hit_exc > hit_inc else "NOT strict — investigate"),
        fallback_overall={f"tier{k}": float((overall == k).mean()) for k in (0, 1, 2)},
        fallback_at_scored_pixels={f"tier{k}": float((scored == k).mean()) for k in (0, 1, 2)},
        n_scored_px=int(scored.size),
        anchor_mae_inclusive=float(inc_err.mean()), anchor_mae_strict=float(str_err.mean()),
        anchor_mae_leak_delta=float(str_err.mean() - inc_err.mean()),
        anchor_mae_leak_pct=float(100 * (str_err.mean() - inc_err.mean()) / str_err.mean()),
    )


if __name__ == "__main__":
    import json
    build_strict_stats()
    a = audit()
    print(json.dumps(a, indent=2))
