#!/usr/bin/env python
"""train.py — train one ANCHOR_improved experiment x seed, then score it.

    python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/A03.yaml --seed 42
    python ANCHOR_improved/scripts/train.py --config ... --seed 42 --smoke --device cuda:0
    python ANCHOR_improved/scripts/train.py --config ... --seed 42 --score-test   # only for frozen candidates

Creates runs/<ID>_seed<k>/ (or --run-dir) with config_resolved.yaml, run.json (status, hashes,
git, environment, launch command, Slurm id), history.csv, best.pt / last.pt, metrics_val.*,
and metrics_test.* when --score-test. A rerun resumes from last.pt (same config hash only).
The val bank is always scored; the test bank only with --score-test (model selection uses val).

Continuation (--init-from <run>): a new run directory starts from another run's last.pt /
best.pt / history.csv (e.g. the 200-epoch run, continued to 400 or with a cosine tail). Only the
continuation keys (train.epochs / lr_schedule / lr_tail_start / lr_min) may differ; the source
checkpoint's hash must match its own config_resolved.yaml. Because every batch is keyed on
(seed, epoch, idx) and the RNG/optimizer states are restored, a constant-LR continuation from
epoch 200 to 400 is the same run as training 400 epochs from scratch.

Release usage (run from the anchor-ntl repository root), as recorded in each checkpoint's
run.json:
  Columbus, from scratch (one command):
    python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/small/S20E2s.yaml --seed 42 --run-mode full --score-test --snapshot-best-at 400,600 --score-snapshots
  City fine-tune from the released Columbus checkpoint (one command):
    python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/cities/S20E2s_FT_paris.yaml --seed 42 --run-mode full --score-test --init-weights checkpoints/paper/S20E2s_seed42_full
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from anchor_improved import config as C  # noqa: E402
from anchor_improved.paths import RUNS  # noqa: E402
from anchor_improved.utils import provenance as P  # noqa: E402


def write_json(path, d):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, default=str))
    tmp.rename(path)


def prepare_continuation(src: Path, run: Path, cfg, new_hash: str) -> dict:
    """Copy src's last.pt / best.pt / history.csv into run (re-keyed to new_hash) unless run
    already has a last.pt (then the normal resume applies). Returns provenance."""
    import shutil
    import torch
    if (run / "last.pt").exists():
        return {"source": str(src), "note": "run already has last.pt; resumed normally"}
    for f in ("last.pt", "best.pt", "history.csv", "config_resolved.yaml"):
        if not (src / f).exists():
            raise FileNotFoundError(f"--init-from: {src / f} missing")
    src_cfg = C._read(src / "config_resolved.yaml")
    diff = C.continuation_compatible(src_cfg, cfg)
    if diff:
        raise RuntimeError(f"--init-from: configs differ outside the continuation keys: {diff}")
    src_hash = C.config_hash(src_cfg)
    out = {"source": str(src), "source_hash": src_hash}
    for f in ("last.pt", "best.pt"):
        ck = torch.load(src / f, map_location="cpu", weights_only=False)
        if ck.get("config_hash") != src_hash:
            raise RuntimeError(f"--init-from: {src / f} hash {ck.get('config_hash')} != source config {src_hash}")
        out[f"source_{f.split('.')[0]}_epoch"] = int(ck["epoch"])
        ck["config_hash"] = new_hash
        torch.save(ck, run / (f + ".tmp"))
        (run / (f + ".tmp")).rename(run / f)
    shutil.copyfile(src / "history.csv", run / "history.csv")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true", help="3 batches, 4 val-loss cases, 2 val scenes")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (full stage: 200)")
    ap.add_argument("--run-mode", default=None, choices=["pilot", "full"])
    ap.add_argument("--score-test", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="score an existing best.pt")
    ap.add_argument("--dry-run", action="store_true", help="resolve config + build model, no training")
    ap.add_argument("--init-from", default=None, help="continue from another run's last.pt (see docstring)")
    ap.add_argument("--snapshot-best-at", default="", help="comma list of epoch counts: keep best_ep<E>.pt")
    ap.add_argument("--init-weights", default=None,
                    help="fine-tune: start from <run>/best.pt weights (fresh optimizer, this config's city)")
    ap.add_argument("--score-snapshots", action="store_true", help="score each best_ep<E>.pt on val (snap_ep<E>/)")
    a = ap.parse_args()

    cfg = C.load(a.config)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.run_mode:
        cfg["experiment"]["run_mode"] = a.run_mode
    h = C.config_hash(cfg)
    cfg["_hash"] = h
    eid = cfg["experiment"]["id"]
    run = Path(a.run_dir) if a.run_dir else RUNS / (f"{eid}_seed{a.seed}" + ("_smoke" if a.smoke else "")
                                                     + ("" if cfg["experiment"]["run_mode"] == "pilot" else "_full"))
    run.mkdir(parents=True, exist_ok=True)
    C.dump({k: v for k, v in cfg.items() if k != "_hash"}, run / "config_resolved.yaml")
    meta_path = run / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"attempts": []}
    meta.update({"experiment_id": eid, "variant": cfg["experiment"]["variant"], "phase": cfg["experiment"]["phase"],
                 "run_mode": cfg["experiment"]["run_mode"], "seed": a.seed, "config_path": str(a.config),
                 "config_hash": h, "information_regime": cfg["experiment"]["information_regime"],
                 "history_regime": cfg["experiment"]["history_regime"],
                 "code": P.code_version(), "data": P.data_fingerprints(cfg["data"]["city"]),
                 "env": P.environment(), "status": "RUNNING"})
    meta["attempts"].append({"start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "command": " ".join(sys.argv), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    write_json(meta_path, meta)
    if a.init_from:
        meta["init_from"] = prepare_continuation(Path(a.init_from), run, {k: v for k, v in cfg.items() if k != "_hash"}, h)
        write_json(meta_path, meta)
    if a.init_weights:
        if a.init_from:
            raise SystemExit("--init-weights and --init-from are exclusive")
        src_ck = Path(a.init_weights) / "best.pt"
        meta["init_weights"] = {"source": str(src_ck), "source_config_hash": __import__("torch").load(
            src_ck, map_location="cpu", weights_only=False).get("config_hash")}
        write_json(meta_path, meta)
    snaps = tuple(int(x) for x in a.snapshot_best_at.split(",") if x)
    logf = open(run / "train.log", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    try:
        import torch
        from anchor_improved.evaluation.evaluate import model_predictor, score
        from anchor_improved.training.trainer import build, train
        t0 = time.time()
        if a.dry_run:
            _, _, model = build(cfg)
            log(f"[dry-run] {eid}: {model.n_params} params, hash {h}")
            meta["status"] = "DRY_RUN"; meta["param_count"] = model.n_params
            write_json(meta_path, meta)
            return
        if not a.skip_train:
            model, builder, best = train(cfg, a.seed, run, a.device, smoke=a.smoke, log=log, snapshot_at=snaps,
                                         init_weights=Path(a.init_weights) / "best.pt" if a.init_weights else None)
            meta["best_val_loss"] = best
        meta["train_seconds"] = time.time() - t0 + meta.get("train_seconds", 0) * 0
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        city, builder, model = build(cfg, ck["feature_stats"])
        model.load_state_dict(ck["model"])
        model.to(a.device)
        meta["param_count"] = model.n_params
        meta["best_epoch"] = ck["epoch"]
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        pred = model_predictor(model, builder, a.device)
        n_masks = int(cfg["eval"]["val_bank_masks"])
        sv = score(pred, city, "val", run, n_val_masks=n_masks, limit_scenes=2 if a.smoke else None, log=log)
        meta["val"] = {"median": sv["median"], "pooled": sv["pooled"]}
        if a.score_snapshots:
            for sp in sorted(run.glob("best_ep*.pt")):
                e = sp.stem.split("_ep")[1]
                cks = torch.load(sp, map_location="cpu", weights_only=False)
                _, _, ms = build(cfg, cks["feature_stats"], city=city)
                ms.load_state_dict(cks["model"])
                ms.to(a.device)
                ss = score(model_predictor(ms, builder, a.device), city, "val", run / f"snap_ep{e}",
                           n_val_masks=n_masks, limit_scenes=2 if a.smoke else None, log=log)
                meta.setdefault("snapshots", {})[e] = {"best_epoch": cks["epoch"], "val_loss": cks["val_loss"],
                                                       "val": {"median": ss["median"], "pooled": ss["pooled"]}}
        if a.score_test:
            st = score(pred, city, "test", run, limit_scenes=2 if a.smoke else None,
                       save_scenes=int(cfg["eval"]["save_prediction_scenes"]), log=log)
            meta["test"] = {"median": st["median"], "pooled": st["pooled"]}
            sb = score(pred, city, "trackb", run, limit_scenes=2 if a.smoke else None, log=log)
            meta["trackb"] = {"median": sb["median"], "pooled": sb["pooled"]}
        if a.device.startswith("cuda"):
            meta["eval_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        meta["status"] = "COMPLETED" if not a.smoke else "SMOKE_OK"
        meta["wall_seconds"] = time.time() - t0
    except Exception as e:  # noqa: BLE001 — every failure is recorded, then re-raised
        meta["status"] = "OUT_OF_MEMORY" if "out of memory" in str(e).lower() else "FAILED"
        meta["error"] = f"{type(e).__name__}: {e}"
        (run / "error.txt").write_text(traceback.format_exc())
        write_json(meta_path, meta)
        raise
    write_json(meta_path, meta)
    log(f"[train.py] {eid} seed {a.seed}: {meta['status']} -> {run}")


if __name__ == "__main__":
    main()
