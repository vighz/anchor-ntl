"""tests/test_anchor_parity.py — the clean ANCHOR package against the code it replaces.

Four checks. 1-3 import the original experiment code READ-ONLY from the sibling folders
(fusion-prior-ablation-ntl and the folders it builds on) and are skipped when those folders are
absent; 4 needs only this repo.

  1 predictions  converted checkpoint == original model, on 3 test scenes (|d| < 1e-6, normalised)
  2 batches      TrainBatches[idx] == the original loader's batch for the same (seed, epoch, idx):
                 visible/hidden pixels, values, prior features, p30, neighbour tokens (exact)
  3 loss         same weights + same batch -> same training loss (|d| < 1e-6), dropout off
  4 test scores  results/cmvit_test/metrics_anchor_seed<k>.csv == the published per-case scores
                 in results/cmvit_test/reference/ (|d R2_COD| <= 1e-5 on all 8,550 cases)

    python -m tests.test_anchor_parity            # 1-3 (needs a GPU or ~10 min CPU) and 4
    python -m tests.test_anchor_parity --only 4
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anchor_ntl.config import PROJ, RESULTS, WORKSPACE
from anchor_ntl.data.field_store import FieldStore
from anchor_ntl.masks.cmvit_mask import is_visible
from anchor_ntl.model.checkpoint import load
from anchor_ntl.model.inputs import AnchorInputs, predict
from anchor_ntl.model.loss import LossConfig, anchor_loss
from anchor_ntl.train.anchor_train import TrainBatches, TrainConfig, forward

FP = WORKSPACE / "fusion-prior-ablation-ntl"
LEGACY_CKPT = str(PROJ / "checkpoints" / "anchor" / "legacy" / "seed{seed}.ckpt")
REF = RESULTS / "cmvit_test" / "reference"


def _legacy(device):
    for p in (FP, WORKSPACE / "exogenous-prior-senseiver-ntl",
              WORKSPACE / "dual-encoder-senseiver-ntl", WORKSPACE / "conditional-senseiver-ntl"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import paths  # noqa: F401  (wires the original sys.path)
    from score_run import build
    return build(LEGACY_CKPT.format(seed=0), device)


def check_predictions(device):
    lm, ll = _legacy(device)
    from retr_eval import predict_fn_for
    fn = predict_fn_for(lm, ll, device)
    model, _ = load(PROJ / "checkpoints" / "anchor" / "seed0.pt", device)
    store = FieldStore()
    inputs = AnchorInputs(store, model.cfg)
    worst = 0.0
    for t in store.split["test"][:3]:
        avail = store.available(t)
        vis = is_visible(avail, 224, 224, 0.75, 33)
        a = predict(model, inputs, t, avail[vis], avail[~vis])
        b = np.asarray(fn(int(t), avail[vis], avail[~vis]))
        worst = max(worst, float(np.abs(a - b).max()))
    assert worst < 1e-6, worst
    print(f"[1 predictions] PASS  max |clean - original| = {worst:.2e} (normalised)")
    return lm, ll


def check_batches_and_loss(lm, ll, device, idx=(0, 7)):
    model, _ = load(PROJ / "checkpoints" / "anchor" / "seed0.pt", device)
    inputs = AnchorInputs(FieldStore(), model.cfg)
    # the original loader in its TRAINING configuration (as train_fp.py builds it)
    from dyn_loader import DynLoader
    from exo_eval import exo_loader_cfg
    cfg = exo_loader_cfg(lm.hparams)
    cfg.update(batch_frames=3, batch_pixels=2048, protocol="cmvit_pub", dyn_channels=[],
               e2_drop_p30=False, train_on_val=False, seed=0)
    old = DynLoader(cfg)
    new = TrainBatches(inputs, TrainConfig(), seed=0)
    assert len(new) == old.num_batches, (len(new), old.num_batches)
    for i in idx:
        old.epoch = new.epoch = 0
        o, n = old[i], new[i]
        sens, coords, field, _, prior, pimg, ni, nv, np30, ng = o
        checks = {"visible tokens": (sens, n["obs"]), "truth": (field, n["truth"]),
                  "p30": (prior[..., 4:5], n["p30"]), "prior features": (prior[..., 5:10], n["fp"]),
                  "prior image": (pimg, n["prior_image"]), "query positions":
                  (coords, model.positions.cpu()[n["query"]]), "neighbour index": (ni, n["nbr_idx"]),
                  "neighbour value": (nv, n["nbr_val"]), "neighbour p30": (np30, n["nbr_p30"]),
                  "neighbour geometry": (ng, n["nbr_geo"])}
        for name, (a, b) in checks.items():
            assert a.shape == b.shape and torch.equal(a.float(), b.float()), name
        # loss on this batch with the same weights, dropout off in both
        lm.eval(); model.eval()
        lm.to(device)
        legacy_loss = float(lm.training_step(tuple(t.to(device) for t in o), i))
        out, b = forward(model, n, device)
        h = lm.hparams
        lc = LossConfig(float(h.lambda_anom), float(h.lin_loss_weight), float(h.lin_huber_delta))
        clean_loss = float(anchor_loss(out, b["truth"], b["p30"], model.cfg.sigma_anom,
                                       model.cfg.log_lmin, model.cfg.log_lmax, lc)[0])
        assert abs(legacy_loss - clean_loss) < 1e-6, (legacy_loss, clean_loss)
        print(f"[2 batches] PASS batch {i}: all {len(checks)} tensors identical")
        print(f"[3 loss]    PASS batch {i}: original {legacy_loss:.8f}  clean {clean_loss:.8f}")


def check_scores(seeds=(0, 1, 2), tol=1e-5):
    for s in seeds:
        mine = RESULTS / "cmvit_test" / f"metrics_anchor_seed{s}.csv"
        ref = REF / f"metrics_anchor_seed{s}.csv"
        if not mine.exists():
            print(f"[4 scores] SKIP seed {s}: run python -m anchor_ntl.eval.cmvit_test "
                  f"--method anchor --seed {s}")
            continue
        a, b = pd.read_csv(mine), pd.read_csv(ref)
        assert len(a) == len(b) == 8550 and (a.date == b.date).all() and (a.iter == b.iter).all()
        worst = {c: float((a[c] - b[c]).abs().max()) for c in ("R2_COD", "MAE", "RMSE", "Bias")}
        assert worst["R2_COD"] <= tol, worst
        print(f"[4 scores] PASS seed {s}: median R2_COD {a.R2_COD.median():.4f} "
              f"(published {b.R2_COD.median():.4f}); max |d| " +
              ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args()
    device = f"cuda:{a.gpu}" if a.gpu is not None else "cpu"
    todo = set(a.only or (1, 2, 3, 4))
    if todo & {1, 2, 3}:
        if not FP.is_dir():
            print("[1-3] SKIP: original experiment code not present")
        else:
            lm, ll = check_predictions(device)
            if todo & {2, 3}:
                check_batches_and_loss(lm, ll, device)
    if 4 in todo:
        check_scores()


if __name__ == "__main__":
    main()
