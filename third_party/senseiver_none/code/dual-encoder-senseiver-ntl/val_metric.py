"""dual-encoder-senseiver-ntl/val_metric.py

**Held-out R2 as the checkpoint signal** — the change that makes this line different from
every frozen run before it.

RESULTS.md caveat 5 records that checkpoint selection was ``last.ckpt`` on train loss with
no validation set. The latent sweep then showed the failure mode concretely: final train
loss fell monotonically with latent width (0.00317 -> 0.00306) while held-out R2 did not
move at all, because the extra capacity went into a train-idiosyncratic bias offset. Train
loss cannot distinguish that from learning. Held-out R2 can.

WHAT IS MEASURED. A fixed bank of validation instances, built once and reused byte-for-byte
at every epoch, scored through the *same* ``retr_eval.predict_fn_for`` the test protocol
uses:

  * frames    — the 2023 validation year (``retr_split``), never trained on;
  * masks     — ``cmvit_is_sensor`` at the test protocol's 75% patch missingness, with a
                dedicated seed (``VAL_MASK_SEED``) that is *not* 33, so the val masks are
                independent of the test bank and of the training draws;
  * pixels    — a fixed subsample of each instance's artificially-masked query pixels
                (``val_pixels``), drawn once so the epoch-to-epoch metric is comparable;
  * metric    — physical radiance, R2 = squared Pearson per instance, **median** over
                instances: the identical statistic RESULTS.md reports on the test set.

The same machinery builds a TRAIN probe (``kind="train"``) on <= 2022 frames, so the
results table can put train R2, val R2 and test R2 side by side on one definition and
overfitting is visible rather than inferred.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths                                              # noqa: F401,E402
import columbus_data                                      # noqa: E402
from cmvit_mask import cmvit_is_sensor                    # noqa: E402
from report_columbus import compute_metrics, radiance     # noqa: E402

VAL_MASK_SEED = 20231           # deliberately not 33 (the frozen test-mask seed)
TRAIN_MASK_SEED = 20221
TEST_MASK_SEED = 20241        # probe bank only (see build_bank); the headline uses seed-33
MASK_RATIO = 0.75               # the test protocol's patch missingness
METRICS = ("R2", "NRMSE", "RMSE", "MAE", "Bias")


def build_bank(loader, kind="val", n_masks=2, n_pixels=4096, n_frames=None,
               mask_ratio=MASK_RATIO, verbose=True):
    """Fixed list of instances: dicts with t / s_idx / q_idx / gt_r (physical radiance).

    Deterministic in every respect — frame list, mask seeds and the pixel subsample are all
    functions of (kind, frame index, mask number), never of the run seed or the epoch."""
    if kind == "val":
        ind, seed0 = loader.val_ind.numpy(), VAL_MASK_SEED
    elif kind == "train":
        ind, seed0 = loader.train_ind.numpy(), TRAIN_MASK_SEED
    elif kind == "test":
        # SCORING ONLY. Never built during fit; the screen script uses it so that train,
        # val and test R2 can be compared on ONE bank definition. The headline test number
        # stays the frozen seed-33 protocol (scoring.score_predictor), not this probe.
        ind, seed0 = loader.test_ind.numpy(), TEST_MASK_SEED
    else:
        raise ValueError(f"kind must be train|val|test, got {kind!r}")
    if ind.size == 0:
        raise ValueError(f"no {kind} frames — is val_split on?")
    if n_frames and n_frames < ind.size:                    # evenly spaced, deterministic
        ind = ind[np.linspace(0, ind.size - 1, int(n_frames)).round().astype(int)]

    meta = loader.norm_meta
    bank = []
    for t in ind.tolist():
        avail = np.where(loader.mask[int(t)].reshape(-1))[0]
        if avail.size < 64:
            continue
        truth_r = radiance(loader.data[int(t)].reshape(-1)[avail], meta)
        for m in range(int(n_masks)):
            is_sensor = cmvit_is_sensor(avail, loader.H, loader.W, mask_ratio,
                                        seed0 + 1000 * m + int(t))
            s_idx, q_idx = avail[is_sensor], avail[~is_sensor]
            if s_idx.size < 8 or q_idx.size < 64:
                continue
            gt = truth_r[~is_sensor]
            if n_pixels and q_idx.size > n_pixels:
                rng = np.random.default_rng([seed0, int(t), int(m)])
                sub = rng.permutation(q_idx.size)[:int(n_pixels)]
                q_idx, gt = q_idx[sub], gt[sub]
            bank.append(dict(t=int(t), iter=int(m), s_idx=s_idx, q_idx=q_idx, gt_r=gt))
    if verbose:
        d = columbus_data.frame_dates()
        nq = int(np.median([b["q_idx"].size for b in bank]))
        ns = int(np.median([b["s_idx"].size for b in bank]))
        print(f"[val_metric] {kind} bank: {len(bank)} instances over "
              f"{len(set(b['t'] for b in bank))} frames "
              f"({d[bank[0]['t']]}..{d[bank[-1]['t']]}), median {nq} query px / "
              f"{ns} sensors, mask_ratio={mask_ratio}, seed0={seed0}", flush=True)
    return bank


def score_bank(bank, predict_fn, meta, verbose=False):
    """{metric: median over instances} — the RESULTS.md statistic, on this bank.

    Non-finite per-instance values are dropped before the median. They are not hypothetical:
    ``compute_metrics`` returns R2 = nan when an instance's predictions are constant over
    the sampled pixels (squared Pearson is undefined), which a no-network baseline like
    V0_strict hits on flat rural frames. Letting one nan through would poison the whole
    median via ``np.median``. Drops are counted and surfaced, never silent."""
    cols = {m: [] for m in METRICS}
    n_drop = {m: 0 for m in METRICS}
    for b in bank:
        pr = radiance(np.asarray(predict_fn(b["t"], b["s_idx"], b["q_idx"]), np.float32), meta)
        gt = b["gt_r"]
        ok = np.isfinite(pr) & np.isfinite(gt)
        if ok.sum() < 8:
            continue
        m = compute_metrics(pr[ok], gt[ok], r2="pearson")
        for k in METRICS:
            if np.isfinite(m[k]):
                cols[k].append(m[k])
            else:
                n_drop[k] += 1
    if verbose and any(n_drop.values()):
        print("[val_metric] dropped non-finite instances: "
              + ", ".join(f"{k}x{n}" for k, n in n_drop.items() if n), flush=True)
    out = {k: float(np.median(v)) for k, v in cols.items() if v}
    out["_n_scored"] = float(len(cols["R2"]))
    out["_n_dropped_R2"] = float(n_drop["R2"])
    return out


class ValR2(pl.Callback):
    """Score the fixed val bank at each epoch end and log ``val_r2`` (+ the other medians).

    ``ModelCheckpoint(monitor="val_r2", mode="max")`` consumes it; Lightning orders
    checkpoint callbacks last, so the value is always logged before it is read.
    ``train_probe_every`` additionally logs ``train_r2`` on the train bank, so the
    train/val gap is recorded epoch by epoch in ``metrics.csv``.
    """

    def __init__(self, loader, device, every=1, n_masks=2, n_pixels=4096,
                 n_frames=None, train_probe_every=10, train_frames=64, csv_path=None):
        self.loader, self.device, self.every = loader, device, int(every)
        self.train_probe_every = int(train_probe_every)
        self.val_bank = build_bank(loader, "val", n_masks, n_pixels, n_frames)
        self.train_bank = build_bank(loader, "train", n_masks, n_pixels, train_frames)
        self.csv_path = Path(csv_path) if csv_path else None
        self.history = []
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.csv_path.exists():        # appended across resumes, never truncated
                self.csv_path.write_text("epoch,val_R2,val_MAE,val_RMSE,val_Bias,"
                                         "train_R2,train_MAE,train_RMSE,train_Bias,"
                                         "fuse_gate\n")

    def _score(self, pl_module, bank):
        from retr_eval import predict_fn_for
        was_training = pl_module.training
        pl_module.eval()
        try:
            fn = predict_fn_for(pl_module, self.loader, self.device)
            return score_bank(bank, fn, self.loader.norm_meta)
        finally:
            if was_training:
                pl_module.train()

    def on_train_epoch_end(self, trainer, pl_module):
        ep = int(trainer.current_epoch)
        last = ep == int(trainer.max_epochs) - 1
        if not (last or ep % self.every == 0):
            return
        v = self._score(pl_module, self.val_bank)
        for k, x in ((k, x) for k, x in v.items() if not k.startswith("_")):
            pl_module.log(f"val_{k.lower() if k == 'R2' else k}", x,
                          on_epoch=True, prog_bar=(k == "R2"), batch_size=1)
        tr = {}
        if last or (self.train_probe_every and ep % self.train_probe_every == 0):
            tr = self._score(pl_module, self.train_bank)
            for k, x in ((k, x) for k, x in tr.items() if not k.startswith("_")):
                pl_module.log(f"train_{k.lower() if k == 'R2' else k}", x,
                              on_epoch=True, batch_size=1)
        # The retrieval stream is gated on by a zero-init scalar, so a FLAT result is only
        # interpretable alongside evidence that the gate actually opened. Record it.
        fg = getattr(pl_module.decoder_1, "fuse_gate", None)
        fg = float(fg.detach()) if fg is not None else float("nan")
        if fg == fg:
            pl_module.log("fuse_gate", fg, on_epoch=True, batch_size=1)
        self.history.append(dict(epoch=ep, val=v, train=tr, fuse_gate=fg))
        print(f"[val] epoch {ep:3d}  val_R2={v.get('R2', float('nan')):.4f}  "
              f"val_MAE={v.get('MAE', float('nan')):.4f}  "
              f"val_Bias={v.get('Bias', float('nan')):+.4f}"
              + (f"  fuse={fg:+.4f}" if fg == fg else "")
              + (f"   |  train_R2={tr['R2']:.4f}  train_MAE={tr['MAE']:.4f}" if tr else ""),
              flush=True)
        if self.csv_path:
            with open(self.csv_path, "a") as f:
                f.write(f"{ep}," + ",".join(f"{v.get(k, float('nan')):.6f}" for k in
                                            ("R2", "MAE", "RMSE", "Bias"))
                        + "," + ",".join(f"{tr.get(k, float('nan')):.6f}" for k in
                                         ("R2", "MAE", "RMSE", "Bias"))
                        + f",{fg:.6f}\n")


class RetrAlphaMonitor(pl.Callback):
    """``AlphaMonitor`` for the retrieval line: same alpha-collapse fail-fast, two fixes.

    1. **It threads the retrieval tokens.** The upstream monitor calls
       ``decoder_1(lat, coords, prior)``, which the retrieval decoder rejects by design.
    2. **It probes a VALIDATION frame, not 2024-08-17.** The upstream probe reads a *test*
       frame for its diagnostic. That is harmless for a metric nothing selects on, but now
       that a proper val split exists there is no reason to touch the test year at all
       during training — so the probe moves to a fixed 2023 date. Nothing in the 2024 test
       set is read between ``fit`` start and ``fit`` end.
    """

    def __init__(self, loader, csv_path, warn_epoch=20, min_median=0.1, n_seeds=3):
        self.loader = loader
        self.csv = Path(csv_path)
        self.warn_epoch, self.min_median, self.n_seeds = int(warn_epoch), float(min_median), int(n_seeds)
        ind = loader.val_ind.numpy() if loader.val_ind.numel() else loader.train_ind.numpy()
        self.t = int(ind[len(ind) // 2])                  # a fixed mid-year held-out frame
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv.exists():
            self.csv.write_text("epoch,mean,median,frac_lt05,frac_gt95,n\n")
        print(f"[alpha] probe frame t={self.t} "
              f"({columbus_data.frame_dates()[self.t]}), {self.n_seeds} masks", flush=True)

    @torch.no_grad()
    def _probe(self, model):
        from retr_eval import predict_fn_for
        L = self.loader
        avail = np.where(L.mask[self.t].reshape(-1))[0]
        fn = predict_fn_for(model, L, model.device)
        out = []
        for s in range(self.n_seeds):
            is_sensor = cmvit_is_sensor(avail, L.H, L.W, MASK_RATIO, s)
            if int((~is_sensor).sum()) < 64:
                continue
            fn(self.t, avail[is_sensor], avail[~is_sensor][:4096])
            if model.decoder_1.last_alpha is None:
                return None
            out.append(model.decoder_1.last_alpha[0, :, 0].cpu().numpy())
        return np.concatenate(out) if out else None

    def on_train_epoch_end(self, trainer, model):
        was_training = model.training
        model.eval()
        try:
            a = self._probe(model)
        finally:
            if was_training:
                model.train()
        if a is None:
            return
        ep = int(trainer.current_epoch)
        med = float(np.median(a))
        with self.csv.open("a") as fh:
            fh.write(f"{ep},{float(a.mean()):.5f},{med:.5f},"
                     f"{float((a < 0.05).mean()):.5f},{float((a > 0.95).mean()):.5f},{a.size}\n")
        model.log("alpha_median", med, on_epoch=True, prog_bar=True, batch_size=1)
        if ep >= self.warn_epoch and med < self.min_median:
            raise RuntimeError(f"[RetrAlphaMonitor] alpha collapse: median={med:.3f} < "
                               f"{self.min_median} at epoch {ep} (V3 failure mode)")
