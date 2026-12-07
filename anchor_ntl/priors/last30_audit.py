"""Audit what the shipped Last_30_Clear_Average layer (CMViT's x2) actually computes, per city.

Candidates at sampled (date, pixel): mean of the 30 most recent values over
  finite_lt  : radiance finite, dates <  t       finite_le : finite, dates <= t
  strict_lt  : strict-clear (finite & MQF HQ), < t   strict_le : strict-clear, <= t
Reports max/median |Last_30 - candidate| and the share of exact matches (|d| < 1e-3).

    python -m anchor_ntl.priors.last30_audit
"""
from __future__ import annotations
import glob, json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, rasterio
from anchor_ntl.config import PROJ, RESULTS
from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT

def _read(f):
    try:
        with rasterio.open(f) as r: return r.read(1)
    except Exception: return None

def audit(city, n_dates=60, n_pix=400, seed=0):
    q = np.load(PROJ / "data_products" / f"qf_{city}.npz")
    dates = list(q["dates"]); H, W = q["shape"]
    strict = np.unpackbits(q["strict"], axis=1)[:, :H*W].astype(bool)
    root = f"{NTL_ROOT}/{CITY_DIRS[city]}"
    def f(d, layer): y=d[:4]; return f"{root}/{y}/{layer}/VNP46A2_{layer}_qflag_t{d.replace('-','_')}.tif"
    with ThreadPoolExecutor(16) as ex:
        rad = list(ex.map(lambda d: _read(f(d, "DNB_BRDF-Corrected_NTL")), dates))
    ok = [i for i, r in enumerate(rad) if r is not None]
    R = np.full((len(dates), H*W), np.nan, np.float32)
    for i in ok: R[i] = rad[i].ravel()
    rng = np.random.default_rng(seed)
    cand = [i for i in range(len(dates)) if dates[i] >= "2016-01-01"]
    out = {k: [] for k in ["finite_lt", "finite_le", "strict_lt", "strict_le"]}
    for i in rng.choice(cand, n_dates, replace=False):
        l30 = _read(f(dates[i], "Last_30_Clear_Average"))
        if l30 is None: continue
        pix = rng.choice(H*W, n_pix, replace=False)
        for k in out:
            valid = np.isfinite(R) if k.startswith("finite") else (strict & np.isfinite(R))
            end = i if k.endswith("lt") else i + 1
            for p in pix:
                v = R[:end, p][valid[:end, p]]
                if len(v) >= 30 and np.isfinite(l30.ravel()[p]):
                    out[k].append(float(l30.ravel()[p] - v[-30:].mean()))
    res = {k: dict(n=len(v), exact_share=float(np.mean(np.abs(v) < 1e-3)) if v else None,
                   median_abs=float(np.median(np.abs(v))) if v else None) for k, v in out.items()}
    return res

if __name__ == "__main__":
    allr = {}
    for c in ["columbus", "phoenix"]:
        allr[c] = audit(c); print(c, json.dumps(allr[c], indent=1), flush=True)
    (RESULTS / "last30_audit.json").write_text(json.dumps(allr, indent=2))
