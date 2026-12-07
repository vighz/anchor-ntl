"""anchor_ntl/data/city_stats.py — per-city constants frozen into the protocol, computed from
each city's TRAINING window only (anchor_ntl/splits.py), strict-clear pixels only.

  mu        city mean radiance for NRMSE_mu, the manuscript's definition (p.19): mean over all
            (strict-clear) pixels of training scenes with < 80 % missing pixels
  iqr       IQR of the same pixel population (NRMSE_iqr)
  q_edges   radiance quantile edges (deciles + 0.99) of the same population: brightness strata
            and the top-10 % / top-1 % tail thresholds
  mu_legacy the same mean with 'finite' (harness) availability, for reference only

    python -m anchor_ntl.data.city_stats
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio

from anchor_ntl.config import FROZEN, PROJ
from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT
from anchor_ntl.masks.bank import CITIES, H, W

from anchor_ntl.splits import windows  # per-city train window (2026-10-14)
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]


def _rad(city, d):
    f = (f"{NTL_ROOT}/{CITY_DIRS[city]}/{d[:4]}/DNB_BRDF-Corrected_NTL/"
         f"VNP46A2_DNB_BRDF-Corrected_NTL_qflag_t{d.replace('-', '_')}.tif")
    with rasterio.open(f) as r:
        return r.read(1).ravel()


def stats(city):
    TRAIN_END = windows(city)["train"][1]
    q = np.load(PROJ / "data_products" / f"qf_{city}.npz")
    dates = [str(d) for d in q["dates"]]
    strict = np.unpackbits(q["strict"], axis=1)[:, :H * W].astype(bool)
    finite = np.unpackbits(q["finite"], axis=1)[:, :H * W].astype(bool)
    import csv
    rows = list(csv.DictReader(open(PROJ / "data_products" / f"qf_{city}_dates.csv")))
    good = {r["date"] for r in rows if r["tif_matches_h5"] == "1"}   # tif exists and == C1 h5
    bad = {r["date"] for r in rows if r["has_h5"] == "1" and r["date"] not in good}
    sel = [i for i, d in enumerate(dates) if d <= TRAIN_END and strict[i].mean() > 0.20
           and d not in bad]
    sel_f = [i for i, d in enumerate(dates) if d <= TRAIN_END and finite[i].mean() > 0.20
             and d not in bad]
    with ThreadPoolExecutor(16) as ex:
        rad = dict(zip(sorted(set(sel) | set(sel_f)),
                       ex.map(lambda i: _rad(city, dates[i]), sorted(set(sel) | set(sel_f)))))
    v = np.concatenate([rad[i][strict[i]] for i in sel])
    vf = np.concatenate([rad[i][finite[i] & np.isfinite(rad[i])] for i in sel_f])
    assert np.isfinite(v).all()
    p25, p75 = np.percentile(v, [25, 75])
    return dict(n_skipped_no_tif_or_mismatch=len(bad), n_scenes=len(sel), n_pixels=int(v.size), mu=float(v.mean()),
                iqr=float(p75 - p25), q_levels=QS,
                q_edges=[float(x) for x in np.quantile(v, QS)],
                mu_legacy_finite=float(vf.mean()), n_scenes_legacy=len(sel_f))


if __name__ == "__main__":
    out = {}
    for c in CITIES:
        out[c] = stats(c)
        print(c, json.dumps(out[c]), flush=True)
    out["_definition"] = ("per-city train window (anchor_ntl/splits.py), scenes with < 80 % missing (strict-clear "
                          "fraction > 0.20), strict-clear pixels; manuscript p.19 rule")
    FROZEN.mkdir(exist_ok=True)
    (FROZEN / "city_stats.json").write_text(json.dumps(out, indent=2))
