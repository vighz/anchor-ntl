#!/usr/bin/env python
"""score_checkpoint.py: score a released checkpoint, leaving checkpoints/paper/ untouched.

scripts/evaluate.py and scripts/eval_geography.py are the scoring code that produced the
paper's numbers. They write their outputs into the run directory they are given. This wrapper
copies a released checkpoint folder (best.pt, config_resolved.yaml, feature_stats.json,
run.json) to a fresh run directory and runs the unchanged script there.

    # Benchmark A (CMViT's test: 171 nights x 50 frozen masks) for ANCHOR seed 42
    python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test
    # quick check on the first 2 test nights (100 cases), compared case by case with the shipped scores
    python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test --limit 2 --compare
    # Benchmark B (real transplanted clouds)
    python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split trackb
    # zero-shot in the five other cities, CMViT's protocol (city statistics) or Columbus statistics
    python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --geography --norm city
    # a city fine-tune is scored on its own city's test set
    python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_FT_paris_seed42_full --split test

Outputs go to ANCHOR_improved/runs/<checkpoint name>/ (or --out): metrics_<split>.csv (one row
per case), metrics_<split>.json (medians and pooled values), and, with --geography,
geography[_citynorm]/<city>/. Needs the data described in docs/DATA.md; the same-input variant
(ANCHOR_composite*) also needs ANCHOR_improved/cache/priors/<city>_last30.npy.

--compare (Columbus checkpoints, --split test or trackb) checks every scored case against the
paper's per-case file results/paper/columbus/<run>/metrics_<split>.csv and prints the largest
absolute difference per metric. The shipped CSVs are rounded to 6 decimals.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent                                   # ANCHOR_improved/
REPO = PROJ.parent                                   # anchor-ntl/
FILES = ("best.pt", "config_resolved.yaml", "feature_stats.json", "run.json")
METRICS = ("R2_COD", "R2", "RMSE", "MAE", "Bias")


def compare(out: Path, name: str, split: str) -> int:
    import numpy as np
    import pandas as pd
    ref_p = REPO / "results" / "paper" / "columbus" / name / f"metrics_{split}.csv"
    if not ref_p.exists():
        print(f"--compare: no shipped per-case file {ref_p.relative_to(REPO)}")
        return 1
    new = pd.read_csv(out / f"metrics_{split}.csv")
    ref = pd.read_csv(ref_p)
    m = new.merge(ref, on=["date", "iter"], suffixes=("", "_paper"))
    if len(m) != len(new):
        print(f"--compare: {len(new) - len(m)} scored cases are not in the shipped file")
        return 1
    worst = {c: float(np.nanmax(np.abs(m[c] - m[c + "_paper"]))) for c in METRICS}
    print(f"--compare: {len(m)} cases vs {ref_p.relative_to(REPO)}")
    for c, v in worst.items():
        print(f"   max |new - paper| {c:7s} {v:.2e}")
    return 0 if max(worst.values()) < 1e-4 else 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="a folder under checkpoints/paper/")
    ap.add_argument("--split", default="test", choices=["test", "trackb", "val", "valb"])
    ap.add_argument("--geography", action="store_true", help="zero-shot in the five other cities")
    ap.add_argument("--norm", default="columbus", choices=["columbus", "city"], help="with --geography")
    ap.add_argument("--cities", default=None, help="with --geography: comma list (default all five)")
    ap.add_argument("--out", default=None, help="run directory to create (default ANCHOR_improved/runs/<name>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="first N nights only")
    ap.add_argument("--compare", action="store_true", help="compare with the shipped per-case scores")
    a = ap.parse_args()

    ck = Path(a.ckpt).resolve()
    missing = [f for f in FILES if not (ck / f).exists()]
    if missing:
        sys.exit(f"{ck}: missing {missing}")
    out = Path(a.out) if a.out else PROJ / "runs" / ck.name
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (out / f).exists():
            shutil.copy2(ck / f, out / f)
    if a.geography:
        cmd = [sys.executable, str(HERE / "eval_geography.py"), "--run-dir", str(out), "--device", a.device,
               "--norm", a.norm]
        if a.cities:
            cmd += ["--cities", a.cities]
    else:
        cmd = [sys.executable, str(HERE / "evaluate.py"), "--run-dir", str(out), "--split", a.split,
               "--device", a.device]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(REPO))
    if rc:
        sys.exit(rc)
    print(f"outputs in {out}")
    if a.compare and not a.geography:
        sys.exit(compare(out, ck.name, a.split))


if __name__ == "__main__":
    main()
