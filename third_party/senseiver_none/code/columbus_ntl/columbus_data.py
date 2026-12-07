"""columbus_ntl/columbus_data.py

Data adapter for the VIIRS nighttime-lights (NTL) field over Columbus
(`<NTL_ROOT>/Columbus/<year>/DNB_BRDF-Corrected_NTL/*.tif`).

Distinguishing property vs the other datasets in this repo: **every daily frame is
partially masked**.  In the raw ``DNB_BRDF-Corrected_NTL`` GeoTIFFs, missing pixels
are ``NaN`` and the mask **varies day to day** (observed 0 %->100 % missing, mean
~68 %).  So, unlike ``senseiver/dataloaders.py`` which derives one *global*
``pix_avail`` from frame 0, here availability is carried as an explicit **per-frame
boolean mask** and consumed by ``columbus_loader.MaskedColumbusLoader``.

We read once (slow: ~4.7k tifs), normalise, and cache to ``columbus_ntl/cache/`` so
later runs are fast.  Nothing under the source tree is copied or moved.

Field / mask convention (phase 1, confirmed with user)
------------------------------------------------------
* field    = raw ``DNB_BRDF-Corrected_NTL`` radiance.
* available = non-NaN pixels of that day's raw tif.
* Both sensors and query/loss points are drawn only from a frame's available pixels;
  truly-missing pixels are never scored (no ground truth for them in phase 1).

Normalisation
-------------
``log1p`` (NTL radiance is heavily right-skewed) then min-max into [0, 1] using the
**train years only** (2012-2024) so 2025 test statistics never leak.  Masked pixels
are filled with 0 in the stored array but are never indexed (the mask governs access),
so the fill value is irrelevant.  ``norm_meta`` stores the constants so evaluation can
invert back to physical radiance.

Train / test split
-------------------
years 2012-2024 -> train, year 2025 -> test (held out).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

# ── paths ──────────────────────────────────────────────────────────────────────
SRC_ROOT = Path("<NTL_ROOT>/Columbus")
PRODUCT = "DNB_BRDF-Corrected_NTL"                 # raw product (has NaN gaps)
PRODUCT_LAST30 = "Last_30_Clear_Average"           # 30-day moving clear-sky composite (0 NaN)
CACHE_DIR = Path(__file__).resolve().parent / "cache"

TRAIN_YEARS = tuple(range(2012, 2025))            # 2012..2024
TEST_YEARS = (2025,)

# reference-paper ("Filling Cloud-Covered NTL" / CMViT) index-based split: the first
# PAPER_TRAIN_N chronological frames = train, the rest = test. On our 4686-frame Columbus
# stack index 1952 lands at 2017-06-09, so the paper's Columbus figure scene (2024-08-17,
# frame index 4524) is held out in the test half — enabling a leakage-free comparison.
PAPER_TRAIN_N = 1952

# reference-paper YEAR split (split_mode='paper_year'): the paper's ACTUAL train=2012-2023 /
# test=2024 partition, filtered to frames whose 2x2-patch missingness is <= PAPER_YEAR_MASK_PCT.
# On our stack this yields 2169 train / 176 test frames, matching the paper's reported 2176/171
# counts and its all-2024 figure dates, while keeping the Columbus figure scene 2024-08-17
# (9.33% masked) cleanly in the held-out test half. See split_indices / percent_masked.
PAPER_YEAR_TRAIN_END = 2023        # frames with year <= this go to train
PAPER_YEAR_MASK_PCT = 71.0         # keep only frames with percent_masked <= this (both halves)

_CACHE = {}                                       # in-process memo


# ── raw read ───────────────────────────────────────────────────────────────────

def _list_frames():
    """(paths, years) for every raw DNB tif, in chronological (year, filename) order."""
    paths, years = [], []
    for year in sorted(int(y) for y in os.listdir(SRC_ROOT)
                       if (SRC_ROOT / y).is_dir() and y.isdigit()):
        d = SRC_ROOT / str(year) / PRODUCT
        if not d.is_dir():
            continue
        # filenames embed t{YYYY}_{MM}_{DD} -> lexical sort == chronological within year
        for f in sorted(os.listdir(d)):
            if f.endswith(".tif"):
                paths.append(d / f)
                years.append(year)
    return paths, np.asarray(years, dtype=np.int32)


def _read_tif(path):
    """(H,W) float32 with NaN at missing pixels (raw radiance)."""
    return np.asarray(Image.open(path), dtype=np.float32)


# ── cache build / load ─────────────────────────────────────────────────────────

def _cache_paths():
    return (CACHE_DIR / "data.npy", CACHE_DIR / "mask.npy",
            CACHE_DIR / "year.npy", CACHE_DIR / "meta.json")


def build_cache(verbose=True):
    """Read every raw tif, normalise on train years, save cache. Returns cache dict."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths, years = _list_frames()
    T = len(paths)
    if T == 0:
        raise RuntimeError(f"No raw tifs found under {SRC_ROOT}/*/{PRODUCT}")

    # probe grid from first frame
    H, W = _read_tif(paths[0]).shape
    raw = np.empty((T, H, W), dtype=np.float32)
    for i, p in enumerate(paths):
        raw[i] = _read_tif(p)
        if verbose and (i % 500 == 0 or i == T - 1):
            print(f"  read {i + 1}/{T} tifs", flush=True)

    mask = ~np.isnan(raw)                                    # available = non-NaN
    is_train = np.isin(years, TRAIN_YEARS)

    # normalisation constants from TRAIN available pixels only (no 2025 leakage)
    train_vals = raw[is_train][mask[is_train]]
    log_train = np.log1p(train_vals)
    lmin, lmax = float(log_train.min()), float(log_train.max())

    # normalise everything with train constants; fill masked pixels with 0
    data = np.zeros((T, H, W), dtype=np.float32)
    logged = np.log1p(np.where(mask, raw, 0.0))
    data[mask] = ((logged[mask] - lmin) / (lmax - lmin)).astype(np.float32)
    np.clip(data, 0.0, 1.0, out=data)                       # test tail can exceed 1

    meta = dict(
        grid=[int(H), int(W)], n_frames=int(T),
        train_years=list(TRAIN_YEARS), test_years=list(TEST_YEARS),
        transform="log1p+minmax", log_lmin=lmin, log_lmax=lmax,
        raw_min=float(np.nanmin(raw)), raw_max=float(np.nanmax(raw)),
        n_train=int(is_train.sum()), n_test=int((~is_train).sum()),
    )

    dpath, mpath, ypath, metapath = _cache_paths()
    np.save(dpath, data)
    np.save(mpath, mask)
    np.save(ypath, years)
    metapath.write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"[columbus_data] cached {T} frames ({H}x{W}) to {CACHE_DIR}")
    return dict(data=data, mask=mask, year=years, meta=meta)


def load_field(rebuild=False):
    """Return dict(data (T,H,W) f32 in [0,1], mask (T,H,W) bool, year (T,), meta).

    Builds the cache on first call; loads it into RAM afterwards (fork-shared across
    DataLoader workers on Linux).
    """
    if "field" in _CACHE and not rebuild:
        return _CACHE["field"]

    dpath, mpath, ypath, metapath = _cache_paths()
    if rebuild or not (dpath.exists() and mpath.exists() and metapath.exists()):
        out = build_cache()
    else:
        out = dict(data=np.load(dpath), mask=np.load(mpath),
                   year=np.load(ypath), meta=json.loads(metapath.read_text()))
    _CACHE["field"] = out
    return out


# ── unit conversions (normalised <-> physical radiance) ────────────────────────

def norm_to_radiance(x, meta):
    """Invert log1p+minmax back to physical NTL radiance."""
    lmin, lmax = meta["log_lmin"], meta["log_lmax"]
    return np.expm1(np.asarray(x) * (lmax - lmin) + lmin)


# ── clear-sky temporal baseline (per-pixel "typical clear night") ──────────────

def _clim(data, mask, idx):
    """Per-pixel mean over clear (available) observations of frames ``idx``.
    Returns (c (H,W) float32, cnt (H,W) int = # clear obs per pixel)."""
    cnt = mask[idx].sum(0)                                 # (H,W) # of clear obs
    s = data[idx].sum(0)                                   # masked pixels are 0 -> sum of clear
    c = np.zeros_like(s, dtype=np.float32)
    nz = cnt > 0
    c[nz] = (s[nz] / cnt[nz]).astype(np.float32)
    return c, cnt


def temporal_baseline(granularity="annual", min_obs=5, rebuild=False, split_mode="year"):
    """Per-pixel clear-sky climatology c(x): mean over TRAIN days of the available
    (non-cloud) normalised DNB value.

    NTL is highly persistent night-to-night, so this temporal average is a strong,
    structure-preserving baseline for cloud-covered pixels (unlike a spatial IDW mean,
    which blurs). Computed from train years only -> no 2025 test leakage.

    granularity:
      'annual'  -> (H,W)     one climatology over ALL clear train days (original).
      'monthly' -> (12,H,W)  bin m-1 = mean over clear train days in calendar month m;
                   any pixel-month with < ``min_obs`` clear obs falls back to the annual
                   mean (empirically never triggers for Columbus, but keeps sparse bins /
                   other cities safe).
      'last30'  -> (T,H,W)    the dataset's own `Last_30_Clear_Average` 30-day moving-window
                   clear-sky composite for EACH frame's date (a real per-date temporal prior,
                   0 NaN, 100% coverage for 2013-2025). Normalised the same way as the field.
                   Dates without a composite (2012 Jan-Jul, before the window fills) fall back
                   to the annual climatology. NOTE: this is a covariate available at inference;
                   the 30-day window for date D may include D's own clear pixels (~1/30 weight),
                   a small self-leak inherent to such composites (CRYSTAL/NASA do likewise).

    ``split_mode`` selects which frames count as "train" for the climatology (see
    ``split_indices``); it MUST match the model's training split so a held-out figure scene
    never leaks into its own climatology. Cached per (granularity, split_mode) so the
    year-split and paper-index climatologies never clobber each other.

    Returns float32 in [0,1] (same normalised space as the field).
    """
    stem = {"annual": "temporal", "monthly": "temporal_monthly",
            "last30": "temporal_last30"}.get(granularity)
    if stem is None:
        raise ValueError(f"unknown granularity {granularity!r}")
    if split_mode != "year":
        stem = f"{stem}_{split_mode}"                 # e.g. temporal_paper_index.npy
    cpath = CACHE_DIR / f"{stem}.npy"
    if cpath.exists() and not rebuild:
        return np.load(cpath)

    f = load_field()
    data, mask, year = f["data"], f["mask"], f["year"]
    tr, _ = split_indices(year, split_mode)
    c_annual, _ = _clim(data, mask, tr)
    if granularity == "annual":
        out = c_annual
    elif granularity == "monthly":
        months = _frame_months()
        assert months.shape[0] == data.shape[0], "frame_dates / cache length mismatch"
        H, W = c_annual.shape
        out = np.zeros((12, H, W), dtype=np.float32)
        for m in range(1, 13):
            cm, cnt = _clim(data, mask, tr[months[tr] == m])
            sparse = cnt < int(min_obs)                   # too few clear obs -> annual fallback
            cm[sparse] = c_annual[sparse]
            out[m - 1] = cm
    else:  # last30: per-date Last_30_Clear_Average composite, aligned to frame index
        lmin, lmax = f["meta"]["log_lmin"], f["meta"]["log_lmax"]
        paths, _ = _list_frames()                         # DNB paths, frame-aligned
        assert len(paths) == data.shape[0], "frame count mismatch"
        H, W = c_annual.shape
        out = np.empty((data.shape[0], H, W), dtype=np.float32)
        n_fallback = 0
        for t, p in enumerate(paths):
            l30 = Path(str(p).replace(PRODUCT, PRODUCT_LAST30))
            if l30.exists():
                raw = np.asarray(Image.open(l30), dtype=np.float32)   # (H,W) radiance, 0 NaN
                c = (np.log1p(np.maximum(raw, 0.0)) - lmin) / (lmax - lmin)
                np.clip(c, 0.0, 1.0, out=c)
                bad = ~np.isfinite(c)                     # guard (composites are gap-free)
                if bad.any():
                    c[bad] = c_annual[bad]
                out[t] = c.astype(np.float32)
            else:
                out[t] = c_annual                         # 2012 Jan-Jul: window not filled yet
                n_fallback += 1
        print(f"[temporal_baseline last30] {n_fallback}/{data.shape[0]} frames "
              f"fell back to annual (no 30-day composite for that date)")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cpath, out)
    return out


# ── split helpers ──────────────────────────────────────────────────────────────

def percent_masked(patch=2):
    """Per-frame missingness on the ``patch``x``patch`` grid, aligned to frame index.

    Returns (T,) float64: ``100 * (#patches with ANY missing pixel) / L`` where L is the
    patch count (12544 for a 224x224 grid at patch=2). A patch counts as cloudy if any of
    its pixels is unavailable — the SAME rule as ``orry_patch_mask``'s ``patch_clear`` — so
    the ``paper_year`` split's filter matches how the eval/training masks treat patches.
    Memoized in ``_CACHE`` (cheap, but called from every ``split_indices('paper_year')``).
    """
    key = f"percent_masked_{patch}"
    if key in _CACHE:
        return _CACHE[key]
    mask = load_field()["mask"]                                # (T,H,W) bool, True=available
    T, H, W = mask.shape
    nh, nw = H // patch, W // patch
    L = nh * nw
    patch_clear = mask.reshape(T, nh, patch, nw, patch).all(axis=(2, 4))   # (T,nh,nw)
    pm = 100.0 * (L - patch_clear.reshape(T, -1).sum(axis=1)) / L
    pm = pm.astype(np.float64)
    _CACHE[key] = pm
    return pm


def split_indices(year, split_mode="year", n_train=None):
    """(train_idx, test_idx) frame indices.

    split_mode='year' (default)  -> train = TRAIN_YEARS (2012-2024), test = TEST_YEARS (2025).
    split_mode='paper_index'     -> index-based split matching the reference paper: the first
                                    ``n_train`` (default PAPER_TRAIN_N=1952) chronological
                                    frames = train, the rest = test. ``year`` is used only for
                                    its length (frames are already in chronological order from
                                    ``_list_frames``). This holds out the paper's Columbus
                                    figure scene (2024-08-17, index 4524).
    split_mode='paper_year'      -> the paper's ACTUAL year split: train = year<=2023, test =
                                    year==2024, both filtered to percent_masked <=
                                    PAPER_YEAR_MASK_PCT (71%). Yields 2169 train / 176 test on
                                    our stack (paper 2176/171), with 2024-08-17 held out in test.
    """
    if split_mode == "paper_index":
        T = len(year)
        n = int(PAPER_TRAIN_N if n_train is None else n_train)
        return np.arange(0, n), np.arange(n, T)
    if split_mode == "paper_year":
        year = np.asarray(year)
        pm = percent_masked()
        assert pm.shape[0] == year.shape[0], "percent_masked / year length mismatch"
        keep = pm <= PAPER_YEAR_MASK_PCT
        train_idx = np.where((year <= PAPER_YEAR_TRAIN_END) & keep)[0]
        test_idx = np.where((year == PAPER_YEAR_TRAIN_END + 1) & keep)[0]
        # leakage guards: no post-2023 frame in train; the Columbus figure scene 2024-08-17
        # (if present in this stack) must be held out in test, never in train.
        assert year[train_idx].max() <= PAPER_YEAR_TRAIN_END, "post-2023 frame leaked into train"
        dates = frame_dates()
        fig = np.where(dates == "2024-08-17")[0]
        if fig.size:
            f = int(fig[0])
            assert f in set(test_idx.tolist()), "2024-08-17 not in paper_year test split"
            assert f not in set(train_idx.tolist()), "2024-08-17 leaked into paper_year train"
        return train_idx, test_idx
    if split_mode != "year":
        raise ValueError(f"unknown split_mode {split_mode!r}")
    train_idx = np.where(np.isin(year, TRAIN_YEARS))[0]
    test_idx = np.where(np.isin(year, TEST_YEARS))[0]
    return train_idx, test_idx


_DATE_RE = re.compile(r"t(\d{4})_(\d{2})_(\d{2})")


def frame_dates():
    """'YYYY-MM-DD' date strings aligned to frame index (parsed from tif filenames).

    Re-lists the source files (same chronological order as the cache) without reading
    them, so figures can be labeled by date with no cache rebuild. The listing is written to
    ``cache/frame_dates.txt``; machines without the source GeoTIFFs (OSC) read that file.
    """
    dates_cache = CACHE_DIR / "frame_dates.txt"
    if not SRC_ROOT.is_dir():
        if not dates_cache.exists():
            raise FileNotFoundError(f"{SRC_ROOT} absent and no {dates_cache} to fall back on")
        return np.array(dates_cache.read_text().split())
    paths, _ = _list_frames()
    out = []
    for p in paths:
        m = _DATE_RE.search(p.name)
        out.append(f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else "unknown")
    if not dates_cache.exists() and CACHE_DIR.is_dir():
        dates_cache.write_text("\n".join(out) + "\n")
    return np.array(out)


def _frame_months():
    """Per-frame calendar month (1..12) aligned to frame index; 0 for unparseable dates."""
    dates = frame_dates()
    return np.array([int(s.split("-")[1]) if s != "unknown" else 0 for s in dates],
                    dtype=np.int64)


def frame_bins(granularity="annual"):
    """Per-frame bin index into the ``temporal_baseline`` stack (aligned to frame index).

    'annual'  -> all zeros (single (H,W) baseline; the loader/eval broadcast a 1-row stack).
    'monthly' -> month-1 in 0..11; unparseable dates (month 0) map to bin 0 as a neutral
                 default (only affects mislabeled frames, none in this dataset).
    'last30'  -> identity arange(T): each frame indexes its own per-date composite row.
    """
    n = len(load_field()["year"])
    if granularity == "annual":
        return np.zeros(n, dtype=np.int64)                           # RAM-cached, no I/O
    if granularity == "last30":
        return np.arange(n, dtype=np.int64)
    return np.clip(_frame_months() - 1, 0, 11).astype(np.int64)


# ── Orry paper artificial cloud mask (shared by loader training + eval) ─────────

def orry_patch_mask(avail, H, W, ratio, rng, patch=2, k=11, ratio_of="total"):
    """The Orry paper's artificial cloud mask, adapted to our sensor/query split.

    Faithful to `REU-2025-Orry-main/models_CloudMask_ViT.py:simulated_cloud_masking`:
      * work on a ``patch``x``patch`` (default 2x2) patch grid;
      * a patch is inherently cloudy if ANY of its pixels is missing (not in ``avail``);
      * smooth a random field on the patch grid with a k x k BOX filter (reflect edges);
      * pick the highest-scoring clear patches into the artificial gap -> contiguous blobs.
    Masked patches -> queries; clear (unmasked) patches -> sensors. Returns a boolean
    ``is_sensor`` over ``avail`` (True = sensor). Metrics are scored on the AVAILABLE query
    pixels (those with ground truth). ``rng`` is a ``numpy.random.Generator``.

    ratio_of='total' (default, EVAL convention): ``ratio`` = TOTAL missingness of the patch
        grid (inherent-cloud patches count toward the target), matching the paper's
        ``target = mask_ratio * L``. On an already-cloudy frame this can add zero artificial
        patches (the query pool then comes only from partially-cloudy patches).
    ratio_of='visible' (TRAINING convention): ``ratio`` = fraction of the currently-CLEAR
        (fully visible) patches to additionally mask. Guarantees a non-empty query pool on
        any frame; on near-clear frames it ~= total missingness, so the training and eval
        masks coincide there.
    """
    nh, nw = H // patch, W // patch
    L = nh * nw
    avail_grid = np.zeros(H * W, dtype=bool)
    avail_grid[avail] = True
    ag = avail_grid.reshape(H, W)
    patch_clear = ag.reshape(nh, patch, nw, patch).all(axis=(1, 3))     # (nh,nw)
    nan_patch = ~patch_clear
    nan_count = int(nan_patch.sum())
    n_clear = int(patch_clear.sum())

    noise = rng.random((nh, nw), dtype=np.float32)
    smooth = uniform_filter(noise, size=int(k), mode="reflect")         # box blur -> blobs
    scores = smooth.copy()
    scores[nan_patch] = -np.inf                                         # never re-pick NaN patches
    if ratio_of == "visible":
        add = int(round(float(ratio) * n_clear))
    elif ratio_of == "total":
        add = int(round(float(ratio) * L)) - nan_count
    else:
        raise ValueError(f"unknown ratio_of {ratio_of!r}")
    add = max(0, min(add, n_clear))
    cloud_patch = np.zeros((nh, nw), dtype=bool)
    if add > 0:
        flat = scores.reshape(-1)
        top = np.argpartition(flat, -add)[-add:]
        cloud_patch.reshape(-1)[top] = True
    masked_patch = nan_patch | cloud_patch                             # (nh,nw)
    masked_pix = np.repeat(np.repeat(masked_patch, patch, 0), patch, 1).reshape(-1)
    is_query = masked_pix[avail]                                       # available & in masked patch
    return ~is_query


if __name__ == "__main__":
    f = load_field()
    data, mask, year, meta = f["data"], f["mask"], f["year"], f["meta"]
    tr, te = split_indices(year)
    avail_frac = mask.reshape(mask.shape[0], -1).mean(axis=1)
    print("grid:", meta["grid"], "frames:", meta["n_frames"])
    print(f"train frames (<=2024): {tr.size}   test frames (2025): {te.size}")
    print(f"available fraction  min {avail_frac.min():.3f}  "
          f"mean {avail_frac.mean():.3f}  max {avail_frac.max():.3f}")
    print(f"norm band: log1p+minmax  log[{meta['log_lmin']:.3f},{meta['log_lmax']:.3f}]"
          f"  raw[{meta['raw_min']:.2f},{meta['raw_max']:.2f}]")
    print("data range:", float(data.min()), float(data.max()),
          " NaNs:", int(np.isnan(data).sum()))
