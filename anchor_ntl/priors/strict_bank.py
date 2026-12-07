"""anchor_ntl/priors/strict_bank.py — strict (< t) 30-observation prior bank for ANY city.

Adapted from dual-encoder-senseiver-ntl/strict_priors.py (same author; read-only there): the
running-sum / ring-buffer loop, the write-BEFORE-update order that makes the window strictly
< t, and the fallback ladder are copied verbatim. The only changes: the frame stack is read
from `<City>/<year>/DNB_BRDF-Corrected_NTL/` for the requested city instead of the Columbus
cache, and the log1p+minmax normalisation constants are a parameter:

  meta="columbus"  Columbus constants (columbus_ntl/cache/meta.json: lmin 0, lmax 8.2404) —
                   what the existing Columbus ANCHOR checkpoints were trained with; used for
                   zero-shot inference in other cities.
  meta="city"      the city's own constants from available pixels in ITS train window
                   (anchor_ntl/splits.py) — for per-city training. (The Columbus cache's lmax
                   was fitted over 2012-2024, i.e. it saw test-year pixels; per-city constants
                   do not repeat that.)

Normalisation is applied exactly as columbus_data.build_cache does (float32 log1p, minmax,
clip to [0, 1], masked pixels = 0), so with meta="columbus" the Columbus bank is reproduced
bit-for-bit (`--verify-columbus`).

    python -m anchor_ntl.priors.strict_bank --cities phoenix dfw cairo paris xian --meta columbus
    python -m anchor_ntl.priors.strict_bank --verify-columbus
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from anchor_ntl.config import PROJ, READONLY
from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT
from anchor_ntl.splits import windows

WINDOW = 30
PRODUCT = "DNB_BRDF-Corrected_NTL"
OUT = PROJ / "data_products" / "priors"


def list_frames(city):
    """Every DNB tif of the city in chronological order (same rule as columbus_data)."""
    root = f"{NTL_ROOT}/{CITY_DIRS[city]}"
    paths, dates = [], []
    for y in sorted(int(y) for y in os.listdir(root) if y.isdigit()):
        d = f"{root}/{y}/{PRODUCT}"
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".tif"):
                paths.append(f"{d}/{f}")
                dates.append("-".join(re.search(r"_t(\d{4})_(\d{2})_(\d{2})", f).groups()))
    return paths, dates


def read_stack(city):
    paths, dates = list_frames(city)
    with ThreadPoolExecutor(16) as ex:
        arrs = list(ex.map(lambda p: np.asarray(Image.open(p), dtype=np.float32), paths))
    return np.stack(arrs), dates


def columbus_meta():
    return json.loads((READONLY["columbus_ntl"] / "cache" / "meta.json").read_text())


def city_meta(raw, dates, city):
    lo, hi = windows(city)["train"]
    sel = np.array([lo <= d <= hi for d in dates])
    m = ~np.isnan(raw[sel])
    lt = np.log1p(raw[sel][m])
    return dict(transform="log1p+minmax", log_lmin=float(lt.min()), log_lmax=float(lt.max()),
                fitted_on=f"available pixels, {lo}..{hi}", n_frames_fit=int(sel.sum()))


def normalise(raw, meta):
    """Exactly columbus_data.build_cache's arithmetic."""
    lmin, lmax = meta["log_lmin"], meta["log_lmax"]
    mask = ~np.isnan(raw)
    data = np.zeros(raw.shape, dtype=np.float32)
    logged = np.log1p(np.where(mask, raw, 0.0))
    data[mask] = ((logged[mask] - lmin) / (lmax - lmin)).astype(np.float32)
    np.clip(data, 0.0, 1.0, out=data)
    return data, mask


def build_strict_stats(data, mask, window=WINDOW, verbose=True):
    """Verbatim loop from strict_priors.build_strict_stats."""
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
        c = np.maximum(cnt, 1)
        mean_t = S / c
        var_t = np.maximum(Q / c - mean_t ** 2, 0.0)
        seen = cnt > 0
        m_row = np.where(seen, mean_t, np.nan)
        s_row = np.where(seen, np.sqrt(var_t), np.nan)
        if seen.any():
            fb_m = float(np.nanmean(m_row)); fb_s = float(np.nanmean(s_row))
            tier[t] = np.where(seen, 0, 1).astype(np.uint8)
        else:
            fb_m = fb_s = 0.0
            tier[t] = 2
        p_mean[t] = np.where(seen, m_row, fb_m).astype(np.float32)
        p_std[t] = np.where(seen, s_row, fb_s).astype(np.float32)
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
    assert np.isfinite(p_mean).all() and np.isfinite(p_std).all()
    return p_mean, p_std, tier.reshape(T, H, W)


def build(city, meta_name):
    raw, dates = read_stack(city)
    meta = columbus_meta() if meta_name == "columbus" else city_meta(raw, dates, city)
    data, mask = normalise(raw, meta)
    pm, ps, tier = build_strict_stats(data, mask)
    out = OUT / f"{city}__{meta_name}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "p_mean30_strict.npy", pm)
    np.save(out / "p_std30_strict.npy", ps)
    np.save(out / "fallback_tier30_strict.npy", tier)
    (out / "frame_dates.txt").write_text("\n".join(dates) + "\n")
    info = dict(city=city, meta_name=meta_name, meta=meta, n_frames=len(dates),
                first=dates[0], last=dates[-1],
                clip_share_above_1=float((np.log1p(raw[~np.isnan(raw)]) - meta["log_lmin"])
                                         .__gt__(meta["log_lmax"] - meta["log_lmin"]).mean()),
                tier_share={f"tier{k}": float((tier == k).mean()) for k in (0, 1, 2)})
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(city, meta_name, json.dumps(info), flush=True)
    return info


def verify_columbus():
    """Rebuild Columbus in memory from the GeoTIFFs and compare with the existing bank."""
    raw, dates = read_stack("columbus")
    data, mask = normalise(raw, columbus_meta())
    pm, ps, tier = build_strict_stats(data, mask, verbose=False)
    ref = READONLY["dual_encoder"] / "data"
    res = {}
    for name, arr in (("p_mean30_strict", pm), ("p_std30_strict", ps),
                      ("fallback_tier30_strict", tier)):
        r = np.load(ref / f"{name}.npy", mmap_mode="r")
        res[name] = dict(shape_equal=r.shape == arr.shape,
                         max_abs_diff=float(np.abs(np.asarray(r, np.float64) - arr).max()))
    print(json.dumps(res, indent=2))
    assert all(v["shape_equal"] and v["max_abs_diff"] == 0.0 for v in res.values()), res
    (PROJ / "results" / "strict_bank_columbus_verify.json").write_text(json.dumps(res, indent=2))
    print("COLUMBUS STRICT BANK REPRODUCED BIT-FOR-BIT")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="*", default=[])
    ap.add_argument("--meta", choices=["columbus", "city"], default="columbus")
    ap.add_argument("--verify-columbus", action="store_true")
    a = ap.parse_args()
    if a.verify_columbus:
        verify_columbus()
    for c in a.cities:
        build(c, a.meta)
