"""anchor_ntl/eval/cmvit_test.py — score any registered method on CMViT's own test (track A).

The test is the CMViT paper's protocol. For Columbus: its 171 test nights (2024-03-12 to
2025-01-30) x 50 cloud masks from its own generator (seeds 33..82, 75 % of the 2x2 patches
hidden) = 8,550 cases. The same protocol is frozen for the five other cities (Phoenix, DFW,
Cairo, Paris, Xi'an; frozen/track_a/). Masks: frozen/track_a/masks_test_<city>.npz. Every
method sees the same visible pixels and is scored on the same hidden valid pixels, in
physical radiance. Outside Columbus, ANCHOR runs zero-shot (trained on Columbus only).

Per case: R2_COD = 1 - SSE/SST (the paper's eq. 14, headline), R2 = squared Pearson,
NRMSE_mu = RMSE / the paper's city mean (frozen/track_a/MANIFEST.json), NRMSE = RMSE /
mean(truth), RMSE, MAE, Bias. One CSV row per case, in the frozen order, so methods compare
case by case. Columbus CSVs go to results/cmvit_test/, other cities to
results/cmvit_test/<city>/.

    python -m anchor_ntl.eval.cmvit_test --method anchor --seed 0 --gpu 0
    python -m anchor_ntl.eval.cmvit_test --method prior --city phoenix
    python -m anchor_ntl.eval.cmvit_test --method anchor --seed 0 --limit 3     # quick look
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from anchor_ntl.config import FROZEN, RESULTS
from anchor_ntl.data.field_store import FieldStore
from anchor_ntl.masks.cmvit_mask import visible_from_packed
from anchor_ntl.methods.registry import REGISTRY, get

CITIES = ("columbus", "phoenix", "dfw", "cairo", "paris", "xian")
COLS = ["frame_idx", "date", "iter", "seed", "N", "R2_COD", "R2", "NRMSE_mu", "NRMSE", "RMSE",
        "MAE", "Bias"]
OUT = RESULTS / "cmvit_test"


def city_mu(city: str) -> float:
    """The paper's city mean radiance (NRMSE_mu denominator), as frozen for track A."""
    man = json.loads((FROZEN / "track_a" / "MANIFEST.json").read_text())
    return float(man["summary"]["paper_city_mu"][city])


def metrics(pred, truth, mu: float) -> dict:
    ok = np.isfinite(pred) & np.isfinite(truth)
    p, y = pred[ok].astype(np.float64), truth[ok].astype(np.float64)
    e = p - y
    sse, sst = float((e ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    rmse = float(np.sqrt((e ** 2).mean()))
    r = np.corrcoef(p, y)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan
    return dict(N=int(ok.sum()), R2_COD=1.0 - sse / sst if sst > 0 else np.nan, R2=float(r * r),
                NRMSE_mu=rmse / mu, NRMSE=rmse / float(y.mean()), RMSE=rmse,
                MAE=float(np.abs(e).mean()), Bias=float(e.mean()))


def cases(store: FieldStore, limit_scenes=None):
    """Yield (t, date, iter, seed, visible_idx, hidden_idx, truth_radiance) in frozen order."""
    z = np.load(FROZEN / "track_a" / f"masks_test_{store.city}.npz")
    date_to_t = {d: i for i, d in enumerate(store.dates)}
    test = set(int(t) for t in store.split["test"])
    last, n_scenes = None, 0
    for j in range(z["date"].shape[0]):
        d = str(z["date"][j])
        t = date_to_t[d]
        assert t in test, f"{d} is not a test night"
        if d != last:
            n_scenes += 1
            last = d
            if limit_scenes and n_scenes > limit_scenes:
                return
            avail = store.available(t)
            truth = store.radiance(store.frame(t)[avail])
        vis = visible_from_packed(z["masked_patch_packed"][j], z["patch_grid"], avail)
        yield t, d, int(z["iter"][j]), int(z["seed"][j]), avail[vis], avail[~vis], truth[~vis]


def score(method: str, out_csv: Path, city="columbus", device="cpu", limit=None, **opts):
    store = FieldStore(city)
    mu = city_mu(city)
    predictor = get(method).builder(store, device=device, **opts)
    rows, t0, last, n_scenes = [], time.time(), None, 0
    for t, d, k, seed, vis, hid, truth in cases(store, limit):
        if d != last:
            n_scenes, last = n_scenes + 1, d
            if n_scenes % 20 == 1:
                print(f"  [{method} {city}] scene {n_scenes}, {len(rows)} cases done, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        m = metrics(np.asarray(predictor(t, vis, hid, seed), np.float32), truth, mu)
        rows.append([t, d, k, seed, m["N"]] + [f"{m[c]:.6f}" for c in COLS[5:]])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    med = {c: float(np.nanmedian([float(r[COLS.index(c)]) for r in rows]))
           for c in ("R2_COD", "MAE", "RMSE", "Bias")}
    print(f"[cmvit_test] {method} {city}: {len(rows)} cases -> {out_csv}  median "
          + "  ".join(f"{k}={v:.4f}" for k, v in med.items()), flush=True)
    return med


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--city", default="columbus", choices=CITIES)
    ap.add_argument("--seed", type=int, default=None, help="trained seed (seeded methods)")
    ap.add_argument("--checkpoint", default=None, help="override the method's checkpoint")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N test nights only")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = get(a.method)
    opts = {}
    if m.seeded:
        opts["seed"] = 0 if a.seed is None else a.seed
    if a.checkpoint:
        opts["checkpoint"] = a.checkpoint
    device = f"cuda:{a.gpu}" if a.gpu is not None else "cpu"
    tag = (a.method + (f"_seed{opts['seed']}" if m.seeded else "")
           + (f"_first{a.limit}" if a.limit else ""))
    out = Path(a.out) if a.out else (OUT if a.city == "columbus" else OUT / a.city) / f"metrics_{tag}.csv"
    score(a.method, out, city=a.city, device=device, limit=a.limit, **opts)


if __name__ == "__main__":
    main()
