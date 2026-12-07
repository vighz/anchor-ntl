"""Frozen scene-level strata edges from each city's TRAINING window only: lunar-irradiance
terciles (per-date mean DNB_Lunar_Irradiance over the city window) and the share of dates
with any snow flag. GHSL built-up strata: NOT built (no GHSL raster on disk, allow_download
false) — logged in PROTOCOL_FREEZE.md.

    python -m anchor_ntl.eval.strata_edges
"""
from __future__ import annotations
import csv, json
import numpy as np
from anchor_ntl.config import FROZEN, PROJ
from anchor_ntl.masks.bank import CITIES
from anchor_ntl.splits import windows

out = {}
for c in CITIES:
    rows = [r for r in csv.DictReader(open(PROJ / "data_products" / f"qf_{c}_dates.csv"))
            if r["has_h5"] == "1" and r["date"] <= windows(c)["train"][1]]
    lun = np.array([float(r["lunar_mean"]) for r in rows if r["lunar_mean"] not in ("", "nan")])
    snow = np.array([int(r["n_snow"]) > 0 for r in rows])
    out[c] = dict(lunar_tercile_edges=[float(x) for x in np.quantile(lun, [1 / 3, 2 / 3])],
                  n_dates=len(rows), share_dates_with_snow=float(snow.mean()))
    print(c, out[c])
(FROZEN / "strata_edges.json").write_text(json.dumps(out, indent=2))
