"""anchor_ntl/data/extract_qf.py — one pass over the raw C1 VNP46A2 tiles for the six cities.

Per (city, date) it stores, on the city's 224x224 grid:
  finite   radiance not fill (== the existing harness's "available" definition)
  strict   strict clear: QF cloud confidence == confident clear AND no cirrus bit AND MQF
           high quality (C1: 0/1) AND radiance not fill
  snow     QF snow/ice bit (or Snow_Flag == 1)
plus per-date scalars: counts per MQF class, per cloud-confidence class among finite pixels,
cirrus/shadow counts, cloud-mask-quality histogram, mean lunar irradiance, and whether the
city GeoTIFF exists and matches the h5 radiance bit-for-bit.

Output: data_products/qf_<city>.npz (bit-packed masks) + qf_<city>_dates.csv.

    python -m anchor_ntl.data.extract_qf --workers 12
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from anchor_ntl.config import PROJ
from anchor_ntl.data import h5tiles as H

OUT = PROJ / "data_products"
START, END = date(2012, 1, 19), date(2025, 1, 31)
COLL = "001"
FIELDS = ["date", "has_h5", "has_tif", "tif_matches_h5", "n_finite", "n_strict",
          "n_mqf0", "n_mqf1", "n_mqf2", "n_conf0", "n_conf1", "n_conf2", "n_conf3",
          "n_cirrus_finite", "n_shadow_finite", "n_cmq0", "n_cmq1", "n_cmq2", "n_cmq3",
          "n_snow", "lunar_mean"]


def _tif(city, d, layer="DNB_BRDF-Corrected_NTL"):
    f = (f"{H.NTL_ROOT}/{H.CITY_DIRS[city]}/{d.year}/{layer}/"
         f"VNP46A2_{layer}_qflag_t{d:%Y_%m_%d}.tif")
    return f if os.path.exists(f) else None


def one(args):
    city, d = args
    import rasterio
    rec = dict(date=d.isoformat())
    L = H.read_layers(city, d, layers=["DNB_BRDF-Corrected_NTL", "Mandatory_Quality_Flag",
                                       "QF_Cloud_Mask", "Snow_Flag", "DNB_Lunar_Irradiance"],
                      collection=COLL)
    tf = _tif(city, d)
    rec["has_tif"] = int(tf is not None)
    if L is None:
        rec.update(has_h5=0, tif_matches_h5=-1)
        return rec, None
    rad = H.radiance(L["DNB_BRDF-Corrected_NTL"], COLL)
    finite = np.isfinite(rad)
    strict = H.strict_clear(L, COLL)
    b = H.qf_bits(L["QF_Cloud_Mask"])
    snow = (b["snow"] & ~b["fill"]) | (L["Snow_Flag"] == 1)
    mqf = L["Mandatory_Quality_Flag"]
    lun = L["DNB_Lunar_Irradiance"]
    lun = lun[lun != 65535].astype(np.float64) * 0.1
    match = -1
    if tf is not None:
        with rasterio.open(tf) as r:
            t = r.read(1)
        same_nan = np.array_equal(np.isfinite(t), finite)
        match = int(same_nan and (not finite.any()
                                   or float(np.abs(t[finite] - rad[finite]).max()) < 1e-3))
    rec.update(has_h5=1, tif_matches_h5=match, n_finite=int(finite.sum()),
               n_strict=int(strict.sum()),
               **{f"n_mqf{k}": int(((mqf == k) & finite).sum()) for k in range(3)},
               **{f"n_conf{k}": int(((b["cloud_conf"] == k) & finite).sum()) for k in range(4)},
               n_cirrus_finite=int((b["cirrus"] & finite).sum()),
               n_shadow_finite=int((b["shadow"] & finite).sum()),
               **{f"n_cmq{k}": int(((b["cm_quality"] == k) & finite).sum()) for k in range(4)},
               n_snow=int(snow.sum()),
               lunar_mean=float(lun.mean()) if lun.size else float("nan"))
    return rec, (np.packbits(finite.ravel()), np.packbits(strict.ravel()),
                 np.packbits(snow.ravel()))


def run(city, workers):
    days = [START + timedelta(i) for i in range((END - START).days + 1)]
    recs, fin, stc, snw, kept = [], [], [], [], []
    with ProcessPoolExecutor(workers) as ex:
        for rec, arr in ex.map(one, [(city, d) for d in days], chunksize=8):
            recs.append(rec)
            if arr is not None:
                kept.append(rec["date"]); fin.append(arr[0]); stc.append(arr[1]); snw.append(arr[2])
    OUT.mkdir(exist_ok=True)
    win = H.city_window(city)
    np.savez_compressed(OUT / f"qf_{city}.npz", dates=np.array(kept), finite=np.stack(fin),
                        strict=np.stack(stc), snow=np.stack(snw), shape=np.array([win.h, win.w]),
                        tiles=np.array(H.tiles_needed(city)), collection=COLL)
    with open(OUT / f"qf_{city}_dates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader()
        for r in recs:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"[qf] {city}: {len(kept)}/{len(days)} dates with h5", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cities", nargs="*", default=list(H.CITY_DIRS))
    a = ap.parse_args()
    for c in a.cities:
        run(c, a.workers)
