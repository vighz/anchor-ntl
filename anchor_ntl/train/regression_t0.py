"""anchor_ntl/train/regression_t0.py — Phase 0.4: retrain T0 (= ANCHOR, e2_mean.yaml) through
the anchor-ntl code path and compare it with the banked reproduction.

The frozen trainer ``exogenous-prior-senseiver-ntl/train_exo.py`` is loaded READ-ONLY by
file path; the only thing changed is its module-level ``RUNS`` directory, redirected into
``anchor-ntl/runs/regression/``. Nothing is written inside the sibling projects
(PYTHONDONTWRITEBYTECODE is set so not even __pycache__ is touched).

    python -m anchor_ntl.train.regression_t0 train --seed 0
    python -m anchor_ntl.train.regression_t0 compare --seed 0
"""
from __future__ import annotations

import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import importlib.util as ilu
import json
from pathlib import Path

from anchor_ntl.config import READONLY, RUNS, RESULTS, gpu_guard

EXO = READONLY["exogenous"]
CONFIG = EXO / "configs" / "e2_mean.yaml"
OUT = RUNS / "regression"


def _load_trainer():
    spec = ilu.spec_from_file_location("_frozen_train_exo", EXO / "train_exo.py")
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUNS = OUT                       # the single redirection
    return mod


def train(seed: int, max_epochs: int | None):
    gpu_guard()                          # pins CUDA_VISIBLE_DEVICES, caps memory fraction
    mod = _load_trainer()
    argv = ["train_exo.py", "--config", str(CONFIG), "--seed", str(seed), "--gpu_device", "0",
            "--run_name", f"t0_e2_mean_seed{seed}"]
    if max_epochs:
        argv += ["--max_epochs", str(max_epochs)]
    sys.argv = argv
    mod.main()


def _val_rows(p: Path):
    return [r for r in csv.DictReader(open(p)) if r.get("val_R2")]


def compare(seed: int):
    """Val-curve identity vs the banked run (no test data involved), then the frozen
    legacy-harness score (176 x 30 seed-33 masks, the protocol T0_REPRODUCTION.md uses)."""
    new = OUT / f"t0_e2_mean_seed{seed}" / "version_0"
    old = EXO / "runs" / f"e2_mean_seed{seed}" / "version_0"
    a, b = _val_rows(new / "val_epoch.csv"), _val_rows(old / "val_epoch.csv")
    n = min(len(a), len(b))
    cols = ["val_R2", "val_MAE", "val_RMSE", "val_Bias"]
    maxd = max(abs(float(x[c]) - float(y[c])) for x, y in zip(a[:n], b[:n]) for c in cols)
    best_new = max(a, key=lambda r: float(r["val_R2"]))
    best_old = max(b, key=lambda r: float(r["val_R2"]))
    rec = dict(seed=seed, epochs_compared=n, val_curve_max_abs_diff=maxd,
               best_epoch_new=int(best_new["epoch"]), best_epoch_banked=int(best_old["epoch"]),
               best_val_r2_new=float(best_new["val_R2"]),
               best_val_r2_banked=float(best_old["val_R2"]))
    print(json.dumps(rec, indent=2))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"regression_t0_seed{seed}_valcurve.json").write_text(json.dumps(rec, indent=2))
    return rec


def score(seed: int):
    """Legacy frozen protocol score (176 x 30 seed-33 Orry masks on 2024 dates). This is the
    OLD harness the banked reference was measured on — NOT the new anchor-ntl frozen test
    set, which stays untouched in this run."""
    gpu_guard()
    sys.path.insert(0, str(EXO)); sys.path.insert(0, str(READONLY["dual_encoder"]))
    import paths  # noqa: F401  (wires the frozen sys.path)
    import scoring
    import torch
    from exo_eval import build, predict_fn_for
    run = OUT / f"t0_e2_mean_seed{seed}" / "version_0"
    ckpt = sorted((run / "checkpoints").glob("best-*.ckpt"))[-1]
    dev = torch.device("cuda:0")
    model, loader = build(str(ckpt), dev)
    out_csv = RESULTS / f"regression_metrics_t0_seed{seed}.csv"
    scoring.score_predictor(predict_fn_for(model, loader, dev), out_csv)
    m = scoring.medians(scoring.read_csv_with_rmse(out_csv))
    print(json.dumps({k: float(v) for k, v in m.items()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "compare", "score"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_epochs", type=int, default=None)
    a = ap.parse_args()
    {"train": lambda: train(a.seed, a.max_epochs), "compare": lambda: compare(a.seed),
     "score": lambda: score(a.seed)}[a.cmd]()
