"""fusion-prior-ablation-ntl/scripts/build_crystal_stack.py — run LOCALLY (needs the GeoTIFFs).

Inputs for CRYSTAL (REU-2025-Orry-main/CRYSTAL_Code/crystal.py, unmodified) on the cmvit_pub
test set, packed so the OSC jobs never need the lab workstation's GeoTIFFs:

  daily stacks 2023-03-01 .. 2025-01-31, one band per frame of our stack:
      ntl  DNB_BRDF-Corrected_NTL radiance (NaN = missing)
      gap  Gap_Filled_DNB_BRDF-Corrected_NTL (used only for CRYSTAL's land-class map)
      qf   Mandatory_Quality_Flag (NaN / no retrieval -> 255), the base daily mask
  class maps (crystal.create_cluster_img on the smoothed gap-filled series, ts_cluster=3,
  NTL_cluster=4, exactly as apply_crystal.py / crystal_repro.py):
      class_2024, class_2025  calendar-year maps          -> variant "published"
      class_past              2023-03-12 .. 2024-03-11    -> variant "pastonly" (ends the day
                                                            before the first test night)

Output: data/crystal_stack.npz (~250 MB compressed).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
ROOT = PROJ.parent
for p in (ROOT / "columbus_ntl", ROOT / "REU-2025-Orry-main" / "CRYSTAL_Code"):
    sys.path.insert(0, str(p))
import columbus_data                                      # noqa: E402
import crystal                                            # noqa: E402  unmodified

DNB, GAP, QF = ("DNB_BRDF-Corrected_NTL", "Gap_Filled_DNB_BRDF-Corrected_NTL",
                "Mandatory_Quality_Flag")
START, END = "2023-03-01", "2025-01-31"
PAST = ("2023-03-12", "2024-03-11")


def read(p):
    return np.asarray(Image.open(p), dtype=np.float32)


def class_map(gap):
    t = time.time()
    smooth = crystal.smooth_daily(gap)
    cm = crystal.create_cluster_img(smooth, np.nanmean(gap, axis=0), ts_cluster=3, NTL_cluster=4)
    print(f"  class map from {gap.shape[0]} days in {time.time() - t:.0f}s", flush=True)
    return cm


def main():
    paths, _ = columbus_data._list_frames()
    dates = np.array([str(d)[:10] for d in columbus_data.frame_dates()])
    idx = np.where((dates >= START) & (dates <= END))[0]
    ntl, gap, qf = [], [], []
    for i in idx:
        s = str(paths[i])
        ntl.append(read(s))
        g = Path(s.replace(DNB, GAP))
        gap.append(read(g) if g.exists() else None)       # 2023-08-29 is absent on disk
        q = read(s.replace(DNB, QF))
        qf.append(np.where(np.isfinite(q), q, 255).astype(np.uint8))
    # a missing gap-filled day (used only for the class map) = mean of its neighbouring days
    for i in [i for i, g in enumerate(gap) if g is None]:
        nb = [gap[j] for j in (i - 1, i + 1) if 0 <= j < len(gap) and gap[j] is not None]
        gap[i] = np.mean(nb, axis=0)
        print(f"[stack] gap-filled layer missing on frame {i}: filled from {len(nb)} neighbours")
    ntl, gap, qf = np.stack(ntl), np.stack(gap), np.stack(qf)
    d = dates[idx]
    print(f"[stack] {d.size} frames {d[0]}..{d[-1]}  ntl {ntl.shape}", flush=True)
    print(f"[stack] gap-filled NaN pixels: {int((~np.isfinite(gap)).sum())} (crystal.smooth_daily interpolates them)", flush=True)

    maps = {}
    for name, (a, b) in {"class_2024": ("2024-01-01", "2024-12-31"),
                         "class_2025": ("2025-01-01", "2025-12-31"),
                         "class_past": PAST}.items():
        sel = (d >= a) & (d <= b)
        print(f"[stack] {name}: {sel.sum()} days {a}..{b}", flush=True)
        maps[name] = class_map(gap[sel])
    out = PROJ / "data" / "crystal_stack.npz"
    np.savez_compressed(out, dates=d, frame_idx=idx, ntl=ntl, gap=gap, qf=qf, **maps)
    print(f"[stack] wrote {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
