"""conditional-senseiver-ntl/priors.py

The **prior bank**: named, independently-maskable prior channels for any (pixel, date).
This is the project's core idea — go beyond CMViT's single mean composite (X⁽²⁾) and give
the decoder several priors plus the signals that say *how much to trust each one*.

Phase 1 builds ``p_std`` first — the bet. CMViT computes the 30-most-recent-clear-sky mean
and **discards** the per-pixel spread across those same 30 observations. That spread is the
single most informative signal for a trust gate: high σ ⇒ the prior is unreliable there.

Definition (matches CMViT's X⁽²⁾ window exactly): for each pixel and date t, take the **30
most recent clear observations at frames ≤ t** (backward per-pixel extension until 30 are
found — "clear" = the DNB tif was non-NaN, i.e. a BRDF-corrected retrieval exists), and
report their per-pixel **mean** (``p_mean30``, = CMViT's X⁽²⁾ mean) and **std** (``p_std``).

Leakage: for a *masked* query pixel at date t, that pixel is cloudy at t (NaN), so t's own
value is NOT in its window — the 30 obs are strictly prior. (Clear pixels at t may include
t, a ~1/30 self-leak identical to CMViT's composite and CRYSTAL/NASA; those pixels are not
the scored queries.) All stats are in the field's NORMALISED (log1p+minmax) space — a
scale-stable dispersion measure for heavy-tailed NTL; the decoder standardises features
anyway. Cached to ``data/`` like ``temporal_last30``.

    .venv/bin/python conditional-senseiver-ntl/priors.py --build --validate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT, ROOT / "columbus_ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import columbus_data                                    # noqa: E402

DATA_DIR = HERE / "data"
WINDOW = 30                                             # CMViT's 30-observation window


def _cache_paths(window=WINDOW):
    return DATA_DIR / f"p_mean{window}.npy", DATA_DIR / f"p_std{window}.npy"


def build_recent_stats(window=WINDOW, rebuild=False, verbose=True):
    """Per-pixel rolling mean & std over the last ``window`` clear (non-NaN) obs at frames
    ≤ t. Returns (p_mean, p_std), each (T, H, W) float32 in normalised space, and caches.

    O(1)-per-observation running sums (S, Q) with a per-pixel ring buffer for eviction, so
    the whole 4686-frame history costs a handful of seconds on the 224×224 chip.
    """
    mpath, spath = _cache_paths(window)
    if mpath.exists() and spath.exists() and not rebuild:
        return np.load(mpath), np.load(spath)

    f = columbus_data.load_field()
    data, mask = f["data"], f["mask"]                   # (T,H,W) f32 normalised; (T,H,W) bool
    T, H, W = data.shape
    P = H * W

    buf = np.zeros((P, window), np.float32)             # ring buffer of last `window` values
    ptr = np.zeros(P, np.int64)                         # next write slot / oldest when full
    cnt = np.zeros(P, np.int64)                         # #valid in buffer (<= window)
    S = np.zeros(P, np.float64)                         # running sum   over the window
    Q = np.zeros(P, np.float64)                         # running sumsq over the window

    p_mean = np.zeros((T, P), np.float32)
    p_std = np.zeros((T, P), np.float32)
    rows = np.arange(P)

    for t in range(T):
        m = mask[t].reshape(-1)
        idx = rows[m]                                   # pixels with a clear obs at t
        if idx.size:
            v = data[t].reshape(-1)[idx].astype(np.float64)
            slot = ptr[idx]
            full = cnt[idx] == window
            old = buf[idx, slot]                        # value being evicted (0 if not full)
            S[idx] += v - np.where(full, old, 0.0)
            Q[idx] += v * v - np.where(full, old.astype(np.float64) ** 2, 0.0)
            buf[idx, slot] = v.astype(np.float32)
            ptr[idx] = (slot + 1) % window
            cnt[idx] = np.minimum(cnt[idx] + 1, window)

        c = np.maximum(cnt, 1)
        mean_t = S / c
        var_t = np.maximum(Q / c - mean_t ** 2, 0.0)
        seen = cnt > 0
        p_mean[t] = np.where(seen, mean_t, 0.0).astype(np.float32)
        p_std[t] = np.where(seen, np.sqrt(var_t), 0.0).astype(np.float32)
        if verbose and (t % 800 == 0 or t == T - 1):
            print(f"  [p_std] {t + 1}/{T} frames", flush=True)

    p_mean = p_mean.reshape(T, H, W)
    p_std = p_std.reshape(T, H, W)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(mpath, p_mean)
    np.save(spath, p_std)
    if verbose:
        print(f"[priors] cached p_mean{window} + p_std{window} -> {DATA_DIR}", flush=True)
    return p_mean, p_std


def build_recent_mean(k, rebuild=False):
    """Short-window prior ``p_recent`` = mean of the k most recent clear obs (k=3,5). Tracks
    fast dynamics the 30-obs mean smooths away. Reuses ``build_recent_stats`` (caches
    p_mean{k}). Returns (T,H,W) float32 normalised."""
    return build_recent_stats(k, rebuild=rebuild, verbose=False)[0]


def build_staleness(rebuild=False, cap_days=180.0, verbose=True):
    """``p_stale`` = calendar days since the **previous** clear observation, per pixel/date
    (recency of the temporal prior; high ⇒ p_mean30 is stale/less trustworthy). Excludes t's
    own obs, so it is NONZERO even for a pixel clear at t — which is exactly the case for a
    synthetically-masked query (clear GT, masked at t): its prior is built from strictly-prior
    obs, and this is their recency. Derived from the availability mask + frame dates (no tif
    reads); capped at ``cap_days``; ``cap_days`` where never yet observed. Cached (T,H,W) f32."""
    spath = DATA_DIR / "p_stale.npy"
    if spath.exists() and not rebuild:
        return np.load(spath)
    f = columbus_data.load_field()
    mask = f["mask"]
    T, H, W = mask.shape
    P = H * W
    # per-frame calendar ordinal (fallback to a running counter for 'unknown' dates)
    from datetime import date as _date
    dates = columbus_data.frame_dates()
    ordinal = np.zeros(T, np.float64)
    last = None
    for t, s in enumerate(dates):
        try:
            y, m, d = (int(x) for x in str(s).split("-"))
            ordinal[t] = _date(y, m, d).toordinal()
        except Exception:
            ordinal[t] = (last + 1) if last is not None else 0
        last = ordinal[t]

    last_clear = np.full(P, np.nan, np.float64)          # ordinal of last clear obs per pixel
    out = np.zeros((T, P), np.float32)
    for t in range(T):
        m = mask[t].reshape(-1)
        seen = ~np.isnan(last_clear)
        gap = np.where(seen, ordinal[t] - last_clear, cap_days)
        np.clip(gap, 0.0, cap_days, out=gap)
        out[t] = gap.astype(np.float32)                  # days since PREVIOUS clear obs (excl. t)
        last_clear[m] = ordinal[t]                       # update AFTER writing (t excluded above)
        if verbose and (t % 1200 == 0 or t == T - 1):
            print(f"  [p_stale] {t + 1}/{T} frames", flush=True)
    out = out.reshape(T, H, W)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(spath, out)
    if verbose:
        med = float(np.median(out[mask]))              # recency at clear-at-t pixels (queries)
        print(f"[priors] cached p_stale -> {spath}  (p50 prior-recency at clear pixels "
              f"{med:.1f}d)", flush=True)
    return out


def validate(window=WINDOW, n_sample=200, seed=0):
    """Sanity-check p_mean30 (our 30-obs backward mean = CMViT X⁽²⁾) against the NASA
    ``Last_30_Clear_Average`` product (``temporal_last30``): high correlation is expected
    (both are ~30 recent clear obs; ours is 30-obs, the product is 30-day, so not identical).
    Also report the p_std distribution so we know the trust signal has real dynamic range.
    """
    f = columbus_data.load_field()
    data, mask, meta = f["data"], f["mask"], f["meta"]
    T, H, W = data.shape
    p_mean, p_std = build_recent_stats(window)
    last30 = np.asarray(columbus_data.temporal_baseline(granularity="last30"), np.float32)

    rng = np.random.default_rng(seed)
    avail_frac = mask.reshape(T, -1).mean(1)
    cand = np.where(avail_frac > 0.3)[0]                # frames with enough clear pixels
    frames = rng.choice(cand, size=min(n_sample, cand.size), replace=False)

    a, b, stds = [], [], []
    for t in frames:
        t = int(t)
        m = mask[t]
        a.append(columbus_data.norm_to_radiance(p_mean[t][m], meta))
        b.append(columbus_data.norm_to_radiance(last30[t][m], meta))
        stds.append(p_std[t][m])
    a, b, stds = np.concatenate(a), np.concatenate(b), np.concatenate(stds)
    r = float(np.corrcoef(a, b)[0, 1])
    mad = float(np.mean(np.abs(a - b)))
    print("\n== p_mean30 (ours, 30-obs) vs Last_30_Clear_Average product (radiance) ==")
    print(f"  frames={frames.size}  pixels={a.size}")
    print(f"  Pearson r = {r:.4f}   mean|Δ| = {mad:.3f} nW   "
          f"(mean radiance {b.mean():.2f})")
    print("\n== p_std distribution (normalised-space std over the 30-obs window) ==")
    qs = np.percentile(stds, [5, 25, 50, 75, 95])
    print(f"  p5..p95: {qs[0]:.4f} {qs[1]:.4f} {qs[2]:.4f} {qs[3]:.4f} {qs[4]:.4f}   "
          f"frac==0: {float((stds == 0).mean()):.3f}")
    return dict(pearson=r, mad=mad, std_pctl=qs.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--recent", default=None, help="comma-separated k for p_recent, e.g. 3,5")
    ap.add_argument("--stale", action="store_true")
    ap.add_argument("--window", type=int, default=WINDOW)
    args = ap.parse_args()
    if args.build or args.rebuild:
        build_recent_stats(args.window, rebuild=args.rebuild)
    if args.recent:
        for k in (int(x) for x in args.recent.split(",")):
            build_recent_mean(k, rebuild=args.rebuild)
            print(f"[priors] built p_recent k={k}")
    if args.stale:
        build_staleness(rebuild=args.rebuild)
    if args.validate:
        validate(args.window)


if __name__ == "__main__":
    main()
