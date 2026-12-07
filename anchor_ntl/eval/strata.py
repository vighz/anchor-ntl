"""anchor_ntl/eval/strata.py — stratification helpers (frozen with the metric code).

Every stratum key is computable BEFORE prediction (from the mask, the causal history or the
prior), except the explicitly labelled GT-brightness slice, which is descriptive only:
binning on ground truth selects on the outcome and manufactures a regression-to-the-mean
'bias' (a lesson from the temporal-senseiver slices: GT-binned Q4 bias was 40-75 % selection).
The primary brightness stratum is therefore the city radiance decile of the PRIOR p30.
"""
from __future__ import annotations

from datetime import date

import numpy as np
from scipy.ndimage import distance_transform_edt

STALENESS_EDGES = [(0, 1), (2, 3), (4, 7), (8, 14), (15, None)]           # calendar days
STALENESS_LABELS = ["0-1d", "2-3d", "4-7d", "8-14d", ">14d"]
DIST_BIN_KM = 0.5
DIST_MAX_BIN_KM = 5.0                                                       # last bin = >= 5 km
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
PX_DEG = 1.0 / 240.0


# ── prior staleness ────────────────────────────────────────────────────────────────
def staleness_days(clear_history, dates, t_index):
    """Days from date t back to the most recent strict-clear observation STRICTLY before t,
    per pixel. clear_history: (T, P) bool aligned with `dates` (ISO strings, ascending).
    Returns float (P,), +inf where the pixel was never clear before t."""
    past = clear_history[:t_index]
    if past.shape[0] == 0:
        return np.full(clear_history.shape[1], np.inf)
    rev = past[::-1]
    any_ = rev.any(0)
    k = np.argmax(rev, axis=0)                                  # rows back from t-1
    ords = np.array([date.fromisoformat(d).toordinal() for d in dates[:t_index]])
    t_ord = date.fromisoformat(dates[t_index]).toordinal()
    last = ords[t_index - 1 - k]
    out = (t_ord - last).astype(float)
    out[~any_] = np.inf
    return out


def staleness_bin(days):
    days = np.asarray(days, float)
    lab = np.full(days.shape, len(STALENESS_EDGES) - 1, int)
    for i, (lo, hi) in enumerate(STALENESS_EDGES[:-1]):
        lab[(days >= lo) & (days <= hi)] = i
    return lab


# ── distance to the nearest observed pixel ─────────────────────────────────────────
def pixel_size_km(lat_deg):
    """(dy, dx) km of a 15-arc-second pixel at latitude `lat_deg` (WGS84 series expansions)."""
    p = np.radians(lat_deg)
    m_per_deg_lat = 111132.954 - 559.822 * np.cos(2 * p) + 1.175 * np.cos(4 * p)
    m_per_deg_lon = 111412.84 * np.cos(p) - 93.5 * np.cos(3 * p)
    return m_per_deg_lat * PX_DEG / 1000.0, m_per_deg_lon * PX_DEG / 1000.0


def distance_to_observed_km(observed, lat_deg):
    """observed: (H, W) bool. Euclidean distance (km) from every pixel to the nearest
    observed pixel centre (0 on observed pixels); inf if nothing is observed."""
    observed = np.asarray(observed, bool)
    if not observed.any():
        return np.full(observed.shape, np.inf)
    return distance_transform_edt(~observed, sampling=pixel_size_km(lat_deg))


def distance_bin(km):
    km = np.asarray(km, float)
    n_bins = int(DIST_MAX_BIN_KM / DIST_BIN_KM)
    return np.minimum(np.floor(km / DIST_BIN_KM), n_bins).astype(int)   # n_bins = '>= 5 km'


# ── brightness ─────────────────────────────────────────────────────────────────────
def brightness_decile(values, q_edges):
    """Decile index 0..9 (+ 10 for the top 1 %) of `values` against the city's training-year
    radiance edges (frozen/city_stats.json q_edges = [q10..q90, q99]).
    PRIMARY use: values = p30 (pre-prediction key). Descriptive use: values = GT."""
    edges = np.asarray(q_edges, float)
    dec = np.searchsorted(edges[:9], np.asarray(values, float), side="right")   # 0..9
    dec = np.where(np.asarray(values, float) > edges[9], 10, dec)
    return dec


# ── scene-level strata ─────────────────────────────────────────────────────────────
def season(iso):
    return SEASONS[int(iso[5:7])]


def tercile(value, edges):
    """edges = (t1, t2) from training-year per-date values (e.g. lunar irradiance)."""
    return int(np.searchsorted(np.asarray(edges, float), value, side="right"))


def stratified(abs_err, labels, n_labels=None):
    """Per-label (n, MAE) of absolute errors; for use per instance before aggregation."""
    labels = np.asarray(labels); abs_err = np.asarray(abs_err, float)
    n_labels = n_labels or int(labels.max()) + 1
    return {int(k): (int((labels == k).sum()),
                     float(abs_err[labels == k].mean()) if (labels == k).any() else float("nan"))
            for k in range(n_labels)}
