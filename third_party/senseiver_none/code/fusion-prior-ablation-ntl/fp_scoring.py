"""fusion-prior-ablation-ntl/fp_scoring.py

**Test protocol `cmvit_pub`** — the released CMViT's own test set and comparison design
(manuscript Fig. 5, p.19-21), applied to every method:

  * frames  — CMViT's 171 test scenes, 2024-03-12 .. 2025-01-30 (data/cmvit_split.json);
  * masks   — 50 cloud patterns per scene from CMViT's own generator
              (``cmvit_mask.cmvit_is_sensor``, op-for-op identical to
              ``simulated_cloud_masking``): 2x2 patches, 11x11 box-filtered uniform noise,
              75 % of ALL patches masked (missing patches count toward the 75 %), seeds
              33 .. 82 (33 is CMViT's inference default). 171 x 50 = 8,550 instances;
  * pixels  — finite radiance pixels inside masked patches (valid ground truth, withheld);
  * metrics — per instance, physical radiance: R2_COD = 1 - SSE/SST (manuscript eq. 14),
              R2 = squared Pearson (our legacy statistic), NRMSE_mu = RMSE / 7.00676
              (eq. 13, CMViT's city mean), NRMSE = RMSE / mean(GT), RMSE, MAE, Bias.

The bank is deterministic (it depends only on the frame's finite mask and the seed), so it is
rebuilt wherever scoring runs and never has to be shipped. Every method is scored on the
identical (frame, seed) instances, so comparisons are paired.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "dual-encoder-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paths                                              # noqa: F401,E402
import columbus_data                                      # noqa: E402
from cmvit_mask import cmvit_is_sensor                    # noqa: E402
from report_columbus import radiance                      # noqa: E402
from dyn_loader import load_cmvit_split                   # noqa: E402

N_MASKS = 50
SEED0 = 33
MASK_RATIO = 0.75
CITY_MU = 7.006749153137207                # CMViT global mean = NRMSE normaliser (eq. 13)
COLS = ["frame_idx", "date", "iter", "seed", "N", "R2_COD", "R2", "NRMSE_mu", "NRMSE",
        "RMSE", "MAE", "Bias"]

_BANK = None


def bank():
    """[(t, date, avail, truth_r, [(iter, seed, is_sensor), ...]), ...] — memoised."""
    global _BANK
    if _BANK is None:
        import torch
        nthreads = torch.get_num_threads()
        torch.set_num_threads(1)     # the tiny per-mask conv is ~86x slower multi-threaded on
        try:                         # an oversubscribed node (414 ms vs 4.8 ms per mask)
            _BANK = _build_bank()
        finally:
            torch.set_num_threads(nthreads)
    return _BANK


def _build_bank():
    f = columbus_data.load_field()
    data, mask, meta = f["data"], f["mask"], f["meta"]
    H, W = mask.shape[1:]
    dates = columbus_data.frame_dates()
    _, _, test = load_cmvit_split()
    out = []
    for t in test.tolist():
        avail = np.where(np.asarray(mask[t]).reshape(-1))[0]
        truth_r = radiance(np.asarray(data[t]).reshape(-1)[avail], meta)
        ms = [(k, SEED0 + k, cmvit_is_sensor(avail, H, W, MASK_RATIO, SEED0 + k))
              for k in range(N_MASKS)]
        out.append((int(t), str(dates[t]), avail, truth_r, ms))
    n = sum(len(b[4]) for b in out)
    print(f"[fp_scoring] cmvit_pub bank: {len(out)} scenes x {N_MASKS} masks = {n} "
          f"instances ({out[0][1]} .. {out[-1][1]})", flush=True)
    return out


def metrics(pr, gt):
    ok = np.isfinite(pr) & np.isfinite(gt)
    pr, gt = pr[ok].astype(np.float64), gt[ok].astype(np.float64)
    e = pr - gt
    sse = float((e ** 2).sum())
    sst = float(((gt - gt.mean()) ** 2).sum())
    rmse = float(np.sqrt((e ** 2).mean()))
    r = np.corrcoef(pr, gt)[0, 1] if pr.std() > 0 and gt.std() > 0 else np.nan
    return dict(N=int(ok.sum()), R2_COD=1.0 - sse / sst if sst > 0 else np.nan,
                R2=float(r * r), NRMSE_mu=rmse / CITY_MU, NRMSE=rmse / float(gt.mean()),
                RMSE=rmse, MAE=float(np.abs(e).mean()), Bias=float(e.mean()))


def score(predict_fn, out_csv, radiance_out=False, progress_every=20):
    """``predict_fn(t, s_idx, q_idx, seed)`` -> predictions at q_idx (normalised unless
    ``radiance_out``). Writes the per-instance CSV; returns {metric: array}."""
    f = columbus_data.load_field()
    meta = f["meta"]
    rows, cols = [], {k: [] for k in COLS[5:]}
    B = bank()
    for i, (t, date, avail, truth_r, ms) in enumerate(B):
        for k, seed, is_sensor in ms:
            s_idx, q_idx = avail[is_sensor], avail[~is_sensor]
            pr = np.asarray(predict_fn(t, s_idx, q_idx, seed), np.float32)
            if not radiance_out:
                pr = radiance(pr, meta)
            m = metrics(pr, truth_r[~is_sensor])
            rows.append([t, date, k, seed, m["N"]] + [f"{m[c]:.6f}" for c in COLS[5:]])
            for c in COLS[5:]:
                cols[c].append(m[c])
        if i % progress_every == 0 or i == len(B) - 1:
            print(f"  [{Path(out_csv).stem}] {i + 1}/{len(B)} scenes ({len(rows)} instances)",
                  flush=True)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(COLS); w.writerows(rows)
    d = {c: np.asarray(v) for c, v in cols.items()}
    print(f"[fp_scoring] wrote {out_csv} ({len(rows)} instances)  median "
          + "  ".join(f"{c}={np.nanmedian(d[c]):.4f}" for c in ("R2_COD", "R2", "NRMSE_mu",
                                                                 "MAE", "Bias")), flush=True)
    return d
