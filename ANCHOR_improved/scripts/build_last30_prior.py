#!/usr/bin/env python
"""build_last30_prior.py — CMViT's 30-observation composite (shipped Last_30) as an anchor prior.

    ANCHOR_improved/environment/geo_venv/bin/python ANCHOR_improved/scripts/build_last30_prior.py [--city phoenix]

Source: <NTL_ROOT>/<City>/<yr>/Last_30_Clear_Average/ (the CMViT x2 input).
The five track-A cities (cities wave, 2026-11-29) use the same rule: the city's own shipped layer,
transformed with the fixed Columbus constants like every other city input, and checked against the
CMViT test copy anchor-ntl/data_products/fields/<city>/last30_test.npy.
It is the arithmetic mean of LINEAR radiance over the 30 most recent MQF = 0 observations strictly
before night t (S20E2s audit §21.2: exact on 11.59 M pixel-nights). Night t never enters it.

Output, aligned row for row with cache/priors/<city>_frames.npy (the split nights: train + val + test,
2,347 for Columbus, so every train / val / test / track-B target night has a row; written here for a
city that has none, by the same rule as build_aux_priors.py):
  cache/priors/<city>_last30.npy    (n, H, W) float32, x = clip((log1p(L) - lmin) / (lmax - lmin), 0, 1),
                                    the same transform as the radiance store and P30
  cache/priors/<city>_last30.json   provenance + statistics fitted on ALL train nights (1,984):
      mu_p, s_p  mean / sd of x over every pixel of every train night (E2 / early-concat standardiser;
                 what eval_geography.py --norm city and the city fine-tunes refit at run start)
      sigma      sd of (truth - composite) over every valid pixel of every train night (head residual scale)
  plus the same statistics for strict P30 on the same pixels, for reference only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anchor_improved.data.store import CityData  # noqa: E402
from anchor_improved.paths import CACHE  # noqa: E402

NTL_ROOT = Path("<NTL_ROOT>")
CITY_DIRS = {"columbus": "Columbus", "phoenix": "Phoenix", "dfw": "Dallas-Fort Worth",   # anchor-ntl h5tiles.CITY_DIRS
             "cairo": "Cairo", "paris": "Paris", "xian": "西安"}
FIELDS = ROOT.parent / "anchor-ntl" / "data_products" / "fields"
# CMViT test copies (radiance, rows = the city's test split in order); Columbus also has the fusion-prior copy
CHECKS = {"columbus": [ROOT.parent / "fusion-prior-ablation-ntl" / "data" / "last30_shipped_test.npy"]}


def path(src, d):
    y, m, dd = d.split("-")
    return src / y / "Last_30_Clear_Average" / f"VNP46A2_Last_30_Clear_Average_qflag_t{y}_{m}_{dd}.tif"


def reader(src):
    def read(d):
        with rasterio.open(path(src, d)) as r:
            return r.read(1).astype(np.float32)
    return read


class Acc:
    """Streaming float64 mean / sd."""

    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0

    def add(self, v):
        v = np.asarray(v, np.float64)
        self.n += v.size
        self.s += float(v.sum())
        self.ss += float((v * v).sum())

    def out(self):
        m = self.s / self.n
        return {"n": int(self.n), "mean": m, "sd": float(np.sqrt(max(self.ss / self.n - m * m, 0.0)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--city", default="columbus", choices=sorted(CITY_DIRS))
    a = ap.parse_args()
    c = CityData(a.city)
    SRC = NTL_ROOT / CITY_DIRS[c.city]
    split_frames = np.unique(np.concatenate([c.split[k] for k in ("train", "val", "test")])).astype(np.int64)
    fp = CACHE / "priors" / f"{c.city}_frames.npy"
    if fp.exists():
        frames = np.load(fp)
        assert np.array_equal(frames, split_frames), f"{fp.name} is not the split nights"
    else:
        frames = split_frames
        np.save(fp, frames)
        print(f"[last30] wrote {fp.name} ({frames.size} split nights)")
    dates = [c.dates[int(t)] for t in frames]
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        L = np.stack(list(ex.map(reader(SRC), dates)))
    assert L.shape == (frames.size, c.H, c.W), L.shape
    assert np.isfinite(L).all(), "shipped Last_30 not finite on a usable night"
    print(f"[last30] read {frames.size} GeoTIFFs in {time.time() - t0:.0f} s; radiance min {L.min():.3f} max {L.max():.1f}")

    # the saved CMViT test copies must equal what we read
    test = c.split["test"]
    row = {int(f): i for i, f in enumerate(frames)}
    got = L[[row[int(t)] for t in test]]
    test_maxdiff = 0.0
    for chk in CHECKS.get(c.city, []) + [FIELDS / c.city / "last30_test.npy"]:
        ref = np.load(chk)
        assert ref.shape == got.shape, f"{chk}: {ref.shape} vs {got.shape}"
        d = float(np.max(np.abs(got - ref)))
        assert d == 0.0, f"shipped Last_30 differs from {chk}: {d}"
        test_maxdiff = max(test_maxdiff, d)

    raw = (np.log1p(L.astype(np.float64)) - c.lmin) / (c.lmax - c.lmin)
    n_lo, n_hi = int((raw < 0).sum()), int((raw > 1).sum())
    X = np.clip(raw, 0.0, 1.0).astype(np.float32)
    del raw
    out = CACHE / "priors" / f"{c.city}_last30.npy"
    np.save(out, X)

    tr = c.split["train"]
    acc = {k: Acc() for k in ("x_all", "p30_all", "res_c", "res_p30", "truth")}
    for t in tr.tolist():
        x = X[row[t]]
        p = np.asarray(c.p30[t], np.float32)
        y = c.frame(t)
        m = c.valid(t)
        acc["x_all"].add(x)
        acc["p30_all"].add(p)
        acc["res_c"].add(y[m] - x[m])
        acc["res_p30"].add(y[m] - p[m])
        acc["truth"].add(y[m])
    st = {k: a.out() for k, a in acc.items()}
    meta = {
        "city": c.city, "built": time.strftime("%Y-%m-%d %H:%M"), "file": out.name,
        "source": str(SRC / "<yr>/Last_30_Clear_Average/VNP46A2_Last_30_Clear_Average_qflag_t<y>_<m>_<d>.tif"),
        "definition": "arithmetic mean of linear radiance over the 30 most recent MQF=0 observations strictly before t "
                      "(CMViT authors' layer; S20E2s audit 21.2)",
        "transform": f"x = clip((log1p(L) - {c.lmin}) / ({c.lmax} - {c.lmin}), 0, 1)",
        "frames": f"{c.city}_frames.npy ({frames.size} usable nights)", "pixels_clipped_low": n_lo, "pixels_clipped_high": n_hi,
        "check_vs_cmvit_test_copy_max_abs_diff_nW": test_maxdiff,
        "train_nights": int(tr.size),
        "mu_p": st["x_all"]["mean"], "s_p": st["x_all"]["sd"], "sigma": st["res_c"]["sd"],
        "mean_truth_minus_composite": st["res_c"]["mean"],
        "reference_p30": {"mu": st["p30_all"]["mean"], "s": st["p30_all"]["sd"], "sd_truth_minus_p30": st["res_p30"]["sd"],
                          "mean_truth_minus_p30": st["res_p30"]["mean"],
                          "note": "same pixels; S20E2s uses mu/s from 48 sampled nights (Columbus 0.1472726 / 0.1241154) "
                                  "and the inherited sigma 0.03793291 (12 nights, synthetic-cloud pixels)"},
        "stats_raw": st,
    }
    (CACHE / "priors" / f"{c.city}_last30.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "stats_raw"}, indent=1))


if __name__ == "__main__":
    main()
