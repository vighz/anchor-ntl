"""anchor_ntl/data/cmvit_split_recon.py — reconstruct, from the manuscript's stated rules,
where each released CMViT checkpoint's chronological train/test split falls.

The checkpoints record only `num_train`; no date list was released and the repo's training
script for the two-input model is absent. Manuscript p.14/p.16 state the rules:
  * scenes with > 75 % missing 2x2 patches are excluded (p.16);
  * dates with < 30 prior clear observations are excluded (p.14) -> x2 composite undefined;
  * chronological split "near the transition between 2023 and 2024, adjusted slightly to
    satisfy batch-size constraints" (p.16); data span Jan 2012 - Jan 2025 (p.13).
Usable count per variant is compared with the paper's train+test totals; the date of the
num_train-th usable scene is the implied last training date. This is EVIDENCE, not proof.

    python -m anchor_ntl.data.cmvit_split_recon
"""
from __future__ import annotations

import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio

from anchor_ntl.config import RESULTS
from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT

PAPER = {  # city: (num_train from ckpt args, n_test from manuscript p.16 or None)
    "columbus": (2176, 171), "phoenix": (3072, 283), "xian": (2144, 205),
    "paris": (1792, 135), "dfw": (2560, None),
}


def _read(f):
    try:
        with rasterio.open(f) as r:
            return r.read(1)
    except Exception:
        return None


def scan(city):
    files = sorted(glob.glob(f"{NTL_ROOT}/{CITY_DIRS[city]}/*/DNB_BRDF-Corrected_NTL/*.tif"))
    files = [f for f in files if "2025_02" not in f and not re.search(r"_t2025_(0[2-9]|1)", f)]

    def one(f):
        d = re.search(r"_t(\d{4})_(\d{2})_(\d{2})", f).groups()
        y = _read(f)
        x2 = _read(f.replace("DNB_BRDF-Corrected_NTL", "Last_30_Clear_Average"))
        if y is None or y.shape != (224, 224):
            return None
        nanp = np.isnan(y).reshape(112, 2, 112, 2).any(axis=(1, 3)).mean()
        return dict(date="-".join(d), pct_masked_patches=float(nanp * 100),
                    pct_missing=float(np.isnan(y).mean() * 100),
                    x2_present=x2 is not None,
                    x2_complete=bool(x2 is not None and np.isfinite(x2).all()))
    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(one, files) if r]
    return sorted(rows, key=lambda r: r["date"])


def main():
    out = {}
    for city, (ntr, nte) in PAPER.items():
        rows = scan(city)
        res = {}
        for name, keep in {
            "patch<=75 & x2 complete": lambda r: r["pct_masked_patches"] <= 75 and r["x2_complete"],
            "patch<=75 & x2 present": lambda r: r["pct_masked_patches"] <= 75 and r["x2_present"],
            "patch<=75 (any x2)": lambda r: r["pct_masked_patches"] <= 75,
            "pixel-missing<80 & x2 complete": lambda r: r["pct_missing"] < 80 and r["x2_complete"],
        }.items():
            u = [r for r in rows if keep(r)]
            last_train = u[ntr - 1]["date"] if len(u) >= ntr else None
            first_test = u[ntr]["date"] if len(u) > ntr else None
            res[name] = dict(n_usable=len(u), n_after_train=max(0, len(u) - ntr),
                             paper_total=(ntr + nte) if nte else None,
                             implied_last_train_date=last_train,
                             implied_first_test_date=first_test,
                             n_2024plus_in_implied_train=sum(
                                 r["date"] >= "2024-01-01" for r in u[:ntr]))
        out[city] = dict(num_train=ntr, paper_n_test=nte, n_scenes_scanned=len(rows),
                         x2_first_date=next((r["date"] for r in rows if r["x2_present"]), None),
                         variants=res)
        print(city, json.dumps(out[city], indent=1), flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cmvit_split_reconstruction.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
