"""fusion-prior-ablation-ntl/train_senseiver_none.py

The **vanilla Senseiver (no prior)** baseline row, retrained under the same rules as every
dual-encoder arm:

  * protocol ``cmvit_pub``: train <= 2023-03-11, val 2023-03-12 .. 2024-03-11, test = CMViT's
    171 scenes x 50 CMViT masks (fp_scoring);
  * checkpoint = minimum **validation loss**, where the loss is this model's own training
    objective (plain MSE, ``SenseiverColumbus.training_step``) on the fixed val bank that the
    dual-encoder arms use (``val_metric.build_bank``: val frames, 2 masks, 4,096 px, seed 20231);
  * 120 epochs, like the grid.

Model and hyperparameters are the banked ``columbus_ntl`` "none" run (configs/senseiver_none.yaml,
nl32, cloud-shaped training masks). After training, the min-val-loss checkpoint is scored.

    python train_senseiver_none.py --seed 0 --gpu_device 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "dual-encoder-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paths                                              # noqa: F401,E402
import torch                                              # noqa: E402
torch.set_float32_matmul_precision("high")
import pytorch_lightning as pl                            # noqa: E402
from pytorch_lightning import Trainer                     # noqa: E402
from pytorch_lightning.callbacks import ModelCheckpoint   # noqa: E402
from pytorch_lightning.loggers import CSVLogger           # noqa: E402
from torch.utils.data import DataLoader                   # noqa: E402

from columbus_loader import MaskedColumbusLoader          # noqa: E402
from columbus_model import SenseiverColumbus              # noqa: E402
from report_columbus import compute_metrics, radiance     # noqa: E402
from val_metric import build_bank                         # noqa: E402
from dyn_loader import load_cmvit_split                   # noqa: E402
import fp_scoring                                         # noqa: E402

RUNS = HERE / "runs"
OUT = HERE / "results" / "test"


def predict_fn_for(model, ds, device, pblk=16384):
    pe = ds.pos_encodings

    @torch.no_grad()
    def fn(t, s_idx, q_idx, seed=None):
        fv = torch.from_numpy(np.asarray(ds.data[int(t)]).reshape(-1))
        s = torch.as_tensor(s_idx, dtype=torch.long)
        sensor_in = torch.cat([fv[s][:, None], pe[s]], dim=-1)[None].to(device)
        q = torch.as_tensor(q_idx, dtype=torch.long)
        out = np.empty(len(q_idx), np.float32)
        for i in range(0, len(q_idx), pblk):
            y = model(sensor_in, pe[q[i:i + pblk]][None].to(device))
            out[i:i + pblk] = y[0, :, 0].float().cpu().numpy()
        return out
    return fn


class VanillaValLoss(pl.Callback):
    """val_loss = pooled MSE (the training objective) on the fixed val bank; also median
    val R2 for the curves."""

    def __init__(self, ds, device, csv_path):
        self.ds, self.device = ds, device
        self.bank = build_bank(ds, "val", n_masks=2, n_pixels=4096)
        self.csv = Path(csv_path)
        if not self.csv.exists():
            self.csv.write_text("epoch,val_loss,val_R2,val_MAE\n")

    def on_train_epoch_end(self, trainer, model):
        was = model.training
        model.eval()
        try:
            fn = predict_fn_for(model, self.ds, self.device)
            se, n, r2, mae = 0.0, 0, [], []
            for b in self.bank:
                pr = fn(b["t"], b["s_idx"], b["q_idx"])
                tgt = np.asarray(self.ds.data[b["t"]]).reshape(-1)[b["q_idx"]]
                se += float(((pr - tgt) ** 2).sum()); n += pr.size
                m = compute_metrics(radiance(pr, self.ds.norm_meta), b["gt_r"], r2="pearson")
                if np.isfinite(m["R2"]):
                    r2.append(m["R2"]); mae.append(m["MAE"])
        finally:
            model.train(was)
        vl, vr, vm = se / n, float(np.median(r2)), float(np.median(mae))
        model.log("val_loss", vl, on_epoch=True, batch_size=1)
        model.log("val_r2", vr, on_epoch=True, batch_size=1)
        ep = int(trainer.current_epoch)
        with self.csv.open("a") as fh:
            fh.write(f"{ep},{vl:.8f},{vr:.6f},{vm:.6f}\n")
        print(f"[val] epoch {ep:3d}  val_loss={vl:.6f}  val_R2={vr:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_device", type=int, default=None)
    ap.add_argument("--max_epochs", type=int, default=120)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--run_suffix", default="")
    ap.add_argument("--limit_batches", type=int, default=None, help="smoke test only")
    ap.add_argument("--skip_score", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load((HERE / "configs" / "senseiver_none.yaml").read_text())
    cfg.update(seed=a.seed, protocol="cmvit_pub", max_epochs=a.max_epochs)
    if a.gpu_device is not None and torch.cuda.is_available():
        cfg.update(accelerator="gpu", gpu_device=[a.gpu_device])
    else:
        cfg.update(accelerator="cpu", gpu_device=None)
    pl.seed_everything(a.seed, workers=True)

    ds = MaskedColumbusLoader(cfg)
    tr, va, te = load_cmvit_split()
    ds.train_ind = torch.as_tensor(tr, dtype=torch.long)
    ds.val_ind = torch.as_tensor(va, dtype=torch.long)
    ds.test_ind = torch.as_tensor(te, dtype=torch.long)
    ds.batch_frames = min(int(ds.batch_frames), int(tr.size))
    ds.num_batches = max(1, int(tr.size) // ds.batch_frames)
    if a.limit_batches:
        ds.num_batches = int(a.limit_batches)
    cfg["num_batches"] = ds.num_batches
    print(f"[senseiver_none] cmvit_pub: train {tr.size} / val {va.size} / test {te.size}, "
          f"{ds.num_batches} batches/epoch", flush=True)

    model = SenseiverColumbus(**cfg)
    run = f"senseiver_none_seed{a.seed}{a.run_suffix}"
    logger = CSVLogger(save_dir=str(RUNS), name=run, version=0)
    logdir = Path(logger.log_dir); logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "run_config.json").write_text(json.dumps(dict(
        git_sha=paths.git_sha(), seed=a.seed, protocol="cmvit_pub",
        ckpt_rule="min val_loss (val bank, plain MSE)",
        num_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad))), indent=2))
    device = f"cuda:{a.gpu_device}" if cfg["accelerator"] == "gpu" else "cpu"
    ckpt = ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1,
                           filename="best-{epoch:02d}", save_last=True,
                           save_on_train_epoch_end=True)
    cbs = [VanillaValLoss(ds, device, logdir / "val_epoch.csv"), ckpt]
    resume = logdir / "checkpoints" / "last.ckpt"
    trainer = Trainer(max_epochs=a.max_epochs, callbacks=cbs,
                      accelerator=cfg["accelerator"],
                      devices=(cfg["gpu_device"] if cfg.get("gpu_device") else "auto"),
                      accumulate_grad_batches=cfg.get("accum_grads", 1),
                      log_every_n_steps=ds.num_batches, logger=logger,
                      enable_progress_bar=False)
    trainer.fit(model, DataLoader(ds, batch_size=None, pin_memory=True, shuffle=True,
                                  num_workers=a.num_workers),
                ckpt_path=str(resume) if resume.exists() else None)
    print(f"[train] BEST val_loss={float(ckpt.best_model_score):.6f} -> {ckpt.best_model_path}",
          flush=True)

    if a.skip_score:
        return
    best = SenseiverColumbus.load_from_checkpoint(ckpt.best_model_path, map_location="cpu")
    best = best.eval().to(device)
    fp_scoring.score(predict_fn_for(best, ds, device), OUT / f"metrics_{run}.csv")


if __name__ == "__main__":
    main()
