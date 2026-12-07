"""Phase 0 smoke test: the released Columbus CMViT loads and runs on ONE 2023 date (CPU).

No metric is computed (2023 dates are, per manuscript p.16, almost certainly inside CMViT's
own training set, so a score would be in-sample anyway). Logs shape, value range, timing.

    python -m anchor_ntl.methods.smoke_cmvit
"""
from __future__ import annotations

import glob
import json
import time

import numpy as np
import rasterio
import torch

from anchor_ntl.config import RESULTS
from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT
from anchor_ntl.methods import cmvit_released as C


def pick_date(city="columbus", year=2023, min_valid=0.6):
    """First 2023 date (chronological) with >= min_valid finite radiance and a NaN-free x2."""
    root = f"{NTL_ROOT}/{CITY_DIRS[city]}/{year}"
    for f in sorted(glob.glob(f"{root}/DNB_BRDF-Corrected_NTL/*.tif")):
        x2f = f.replace("DNB_BRDF-Corrected_NTL", "Last_30_Clear_Average")
        try:
            with rasterio.open(f) as r:
                y = r.read(1)
            with rasterio.open(x2f) as r:
                x2 = r.read(1)
        except Exception:
            continue
        if np.isfinite(y).mean() >= min_valid and np.isfinite(x2).all():
            return f, x2f, y, x2
    raise RuntimeError("no usable 2023 date")


def main():
    torch.set_num_threads(4)
    f, x2f, y, x2 = pick_date()
    t0 = time.perf_counter()
    model, norm, args, ep = C.load(*C.CHECKPOINTS["columbus"])
    t_load = time.perf_counter() - t0
    times = []
    for _ in range(3):
        t = time.perf_counter()
        out, pmask = C.reconstruct(model, norm, y, x2)
        times.append(time.perf_counter() - t)
    rec = dict(checkpoint=f"{C.CHECKPOINTS['columbus'][0]}/checkpoint-{ep}.pth",
               params=int(sum(p.numel() for p in model.parameters())),
               norm=list(norm), date_file=f.split("/")[-1], x2_file=x2f.split("/")[-1],
               input_shape=list(y.shape), input_finite_frac=float(np.isfinite(y).mean()),
               output_shape=list(out.shape), output_finite=bool(np.isfinite(out).all()),
               output_min=float(out.min()), output_max=float(out.max()),
               output_mean=float(out.mean()),
               input_radiance_min=float(np.nanmin(y)), input_radiance_max=float(np.nanmax(y)),
               x2_min=float(x2.min()), x2_max=float(x2.max()),
               patch_mask_frac=float(pmask.mean()), device="cpu", threads=4,
               load_s=round(t_load, 3), forward_s=[round(t, 3) for t in times])
    print(json.dumps(rec, indent=2))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "smoke_cmvit_columbus.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
