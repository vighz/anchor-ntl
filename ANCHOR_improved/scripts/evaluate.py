#!/usr/bin/env python
"""evaluate.py — score a finished run (best.pt) on the val or test bank.

    python ANCHOR_improved/scripts/evaluate.py --run-dir ANCHOR_improved/runs/A03_seed42 --split test

Test scoring is for frozen candidates only (reports/model_selection.md); --split val is the
selection bank. Writes metrics_<split>.csv/.json into the run directory (atomic).

Release note: this writes into --run-dir and updates its run.json. To score a released
checkpoint without touching checkpoints/paper/, use scripts/score_checkpoint.py, which copies
the checkpoint to a fresh run directory first and then calls the same scoring code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anchor_improved import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", choices=["val", "test", "trackb", "valb"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None, help="first N scenes only")
    a = ap.parse_args()
    import torch
    from anchor_improved.evaluation.evaluate import model_predictor, score
    from anchor_improved.training.trainer import build
    run = Path(a.run_dir)
    if not (run / "best.pt").exists():
        sys.exit(f"{run}/best.pt not found: train first")
    cfg = C.to_cfg(C._read(run / "config_resolved.yaml"))
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    city, builder, model = build(cfg, ck["feature_stats"])
    model.load_state_dict(ck["model"])
    model.to(a.device)
    s = score(model_predictor(model, builder, a.device), city, a.split, run,
              n_val_masks=int(cfg["eval"]["val_bank_masks"]), limit_scenes=a.limit,
              save_scenes=int(cfg["eval"]["save_prediction_scenes"]) if a.split == "test" else 0)
    meta = json.loads((run / "run.json").read_text())
    meta[a.split] = {"median": s["median"], "pooled": s["pooled"]}
    (run / "run.json").write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
