"""anchor_improved/training/trainer.py — training loop on the established recipe.

Recipe (anchor-ntl/anchor_ntl/train/anchor_train.py, reproduced, not modified): Columbus
CMViT-window split (train <= 2023-03-11, 1,984 usable nights; val 2023-03-12..2024-03-11, 192);
3 nights per batch, CMViT masks hiding U(0.65, 0.85) of 2x2 patches, 2,048 hidden queries per
night, every draw keyed on (seed, epoch, batch); Adam lr 1e-4, no decay/schedule; loss =
anchor_ntl.model.loss.anchor_loss (imported read-only); checkpoint = min validation loss on the
fixed bank (192 val nights x 2 masks x <= 4,096 px), pooled exactly as the established rule.

Run directory (runs/<id>_seed<k>/): config_resolved.yaml, run.json (hashes, git, env, status),
feature_stats.json, history.csv, best.pt, last.pt, and on failure error.txt.

Paper model (S20E2s): 800 epochs from scratch, Adam lr 1e-4 constant, 3 nights x 2,048
queries per step, training masks U(0.65, 0.85), fp32, no gradient clipping; validation bank
192 nights x 2 masks x 4,096 pixels; loss = anchor_ntl.model.loss.anchor_loss with
lambda_anom 1.0, lin_weight 0.02, huber_delta 1.0. City fine-tunes start from the Columbus
best.pt (scripts/train.py --init-weights) with lr 2e-5 cosine to 1e-6 over 200 epochs.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anchor_improved.data.batches import SceneBuilder, TrainScenes, collate, validation_bank
from anchor_improved.data.store import CityData
from anchor_improved.models.anchor import AnchorImproved
from anchor_improved.models.senseiver import SenseiverBaseline
from anchor_improved.paths import use_anchor_ntl

use_anchor_ntl()
from anchor_ntl.model.loss import LossConfig, anchor_loss, brightness_weight, linear_z_loss  # noqa: E402
from anchor_improved.training.losses import ExtLossConfig, objective  # noqa: E402


def build(cfg, stats=None, city=None):
    city = city or CityData(cfg.data.city)
    builder = SceneBuilder(city, cfg, stats)
    dims = {"H": city.H, "W": city.W, "km_dy": city.km_dy, "km_dx_row": city.km_dx_row,
            "n_aux": len(builder.aux.names) if builder.aux else 0,
            "aux_names": builder.aux.names if builder.aux else [],
            "n_early": len(builder.early.names) if builder.early else 0,
            "n_weather": builder.wq.dim() if builder.wq else 0,
            "rnorm_sd": builder.rnorm[1] if getattr(builder, "rnorm", None) else None}
    model = SenseiverBaseline(cfg, dims) if cfg.model.get("arch", "anchor") == "senseiver" else AnchorImproved(cfg, dims)
    return city, builder, model


def loss_kind(cfg) -> str:
    return str(cfg.loss.get("kind", "anchor"))


def ext_loss_cfg(cfg) -> ExtLossConfig:
    return ExtLossConfig.from_cfg({k: v for k, v in dict(cfg.loss).items() if k != "kind"})


def _worker_init(_):
    torch.set_num_threads(1)          # the CMViT mask generator's conv must not oversubscribe cores


def to_dev(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def validation(model, builder, bank, lc: ExtLossConfig, device, kind: str = "anchor"):
    """One pass over the fixed bank -> {loss, r2_median, r2_pooled, mae_median}.
    loss: established config -> the established pooled rule (sum B e^2 + lambda sum B a^2) / sum B
    + w * mean(linear); extension config -> mean over cases of the configured objective;
    kind "mse" (Senseiver) -> pooled mean squared error in normalised log space, sum e^2 / n.
    r2_*: R2_COD in linear radiance (official per-case formula), median over cases / pooled."""
    model.eval()
    c = builder.c
    est, blc = lc.established(), lc.base()
    sB = sR = sA = sL = sX = 0.0
    mse = kind == "mse"
    sE = nE = 0.0
    r2s, maes = [], []
    psse = pn = psy = psyy = 0.0
    for t, vis, hid in bank:
        b = to_dev(collate([builder.build(t, vis, hid)]), device)
        out = model(b)
        truth, p30 = b["truth"], out.get("base", b["p30q"])
        if mse:
            sE += float(((out["y"] - truth) ** 2).sum()); nE += truth.numel()
        elif est:
            Bw = brightness_weight(truth, c.lmin, c.lmax)
            sB += float(Bw.sum())
            sR += float((Bw * (out["y"] - truth) ** 2).sum())
            sA += float((Bw * (model.head.sigma * out["r"] - (truth - p30)) ** 2).sum())
            if blc.lin_weight:
                sL += float(linear_z_loss(out["y"], truth, c.lmin, c.lmax, blc.huber_delta))
        else:
            sX += float(objective(out, truth, p30, model.head.sigma, c.lmin, c.lmax, lc)[0])
        Lp = torch.expm1(out["y"].double() * (c.lmax - c.lmin) + c.lmin).reshape(-1)
        Lt = torch.expm1(truth.double() * (c.lmax - c.lmin) + c.lmin).reshape(-1)
        e = Lp - Lt
        sse, sst = float((e ** 2).sum()), float(((Lt - Lt.mean()) ** 2).sum())
        r2s.append(1.0 - sse / sst if sst > 0 else float("nan"))
        maes.append(float(e.abs().mean()))
        psse += sse; pn += Lt.numel(); psy += float(Lt.sum()); psyy += float((Lt ** 2).sum())
    model.train()
    n = max(len(bank), 1)
    loss = (sE / max(nE, 1)) if mse else ((sR + blc.lambda_anom * sA) / (sB + 1e-8) + blc.lin_weight * sL / n) if est else sX / n
    psst = psyy - psy ** 2 / max(pn, 1)
    return {"loss": loss, "r2_median": float(np.nanmedian(r2s)), "r2_pooled": 1.0 - psse / psst,
            "mae_median": float(np.median(maes))}


def validation_loss(model, builder, bank, lc, device):
    """Backward-compatible wrapper (established LossConfig or ExtLossConfig)."""
    if isinstance(lc, LossConfig):
        lc = ExtLossConfig(lambda_anom=lc.lambda_anom, lin_weight=lc.lin_weight, huber_delta=lc.huber_delta)
    return validation(model, builder, bank, lc, device)["loss"]


def lr_at(tc, epoch: int) -> float:
    """Per-epoch learning rate: constant (established recipe) or a cosine tail that decays from
    lr to lr_min over epochs [lr_tail_start, epochs)."""
    lr, kind = float(tc.lr), tc.get("lr_schedule", "constant")
    if kind == "constant":
        return lr
    assert kind == "cosine_tail", kind
    start, end, lo = int(tc.get("lr_tail_start", 0)), int(tc.epochs), float(tc.get("lr_min", 0.0))
    if epoch < start:
        return lr
    return lo + 0.5 * (lr - lo) * (1 + math.cos(math.pi * (epoch - start) / max(end - start, 1)))


def train(cfg, seed: int, run_dir: Path, device: str, smoke: bool = False, log=print, snapshot_at=(),
          init_weights: Path | None = None):
    """snapshot_at: epoch counts E at which best.pt (min val loss over epochs < E) is copied to
    best_ep<E>.pt, so a long run also yields its shorter-budget checkpoint.
    init_weights: a checkpoint whose model weights start a fresh run (fine-tuning: new optimizer,
    epoch 0, the run's own city / feature statistics); ignored when the run resumes from last.pt."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    city, builder, model = build(cfg)
    model.to(device)
    (run_dir / "feature_stats.json").write_text(json.dumps(builder.stats(), indent=2))
    lc = ext_loss_cfg(cfg)
    kind = loss_kind(cfg)
    tc = cfg.train
    patience = int(tc.get("early_stop_patience", 0))
    select_by = tc.get("select_by", "loss")      # loss (established) | val_r2 (median per-case R2_COD)
    assert select_by in ("loss", "val_r2"), select_by
    if kind == "mse":
        log("[train] loss: plain MSE (sum) in normalised log space (Senseiver)")
    elif not lc.established():
        log(f"[train] extension loss: {lc}")
    opt = torch.optim.Adam(model.parameters(), lr=float(tc.lr))
    data = TrainScenes(builder, cfg, seed)
    bank = validation_bank(city, tc)
    if smoke:
        bank = bank[:4]
    start, best, best_epoch = 0, float("inf"), -1
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("config_hash") != cfg.get("_hash"):
            raise RuntimeError("last.pt was written by a different config; refusing to resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        start, best = ck["epoch"] + 1, ck["best"]
        best_epoch = int(ck.get("best_epoch", -1))
        torch.set_rng_state(ck["torch_rng"])
        log(f"[train] resumed at epoch {start} (best {select_by} {best:.6f})")
    elif init_weights is not None:
        ck0 = torch.load(init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"])          # strict: architecture must match exactly
        log(f"[train] initialised from {init_weights} (epoch {ck0.get('epoch')}, val {ck0.get('val_loss')})")
    log(f"[train] {model.n_params} trainable params, {len(data)} batches/epoch, {len(bank)} val cases, {device}")
    hist = run_dir / "history.csv"
    if not hist.exists():
        hist.write_text("epoch,train_loss,val_loss,minutes,steps_per_s,peak_mem_gb,retr_gate,alpha_mean\n")
    vm_log = run_dir / "val_metrics.csv"
    if not vm_log.exists():
        vm_log.write_text("epoch,val_loss,val_r2_median,val_r2_pooled,val_mae_median,selected\n")
    lr_log = run_dir / "lr.csv"
    epochs = 1 if smoke else int(tc.epochs)
    use_amp = bool(tc.amp) and device.startswith("cuda")
    for epoch in range(start, epochs):
        t0, data.epoch = time.time(), epoch
        lr = lr_at(tc, epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        if tc.get("lr_schedule", "constant") != "constant":
            with open(lr_log, "a") as f:
                f.write(f"{epoch},{lr:.8g}\n")
        loader = DataLoader(data, batch_size=None, shuffle=True, pin_memory=device.startswith("cuda"),
                            num_workers=0 if smoke else int(tc.num_workers),
                            persistent_workers=False, prefetch_factor=None if smoke else 4,
                            worker_init_fn=_worker_init)
        model.train()
        total, n, amean = 0.0, 0, 0.0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for i, b in enumerate(loader):
            b = to_dev(b, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(b)
            out = {k: v.float() for k, v in out.items()}
            if kind == "mse":
                loss = torch.nn.functional.mse_loss(out["y"], b["truth"], reduction="sum")   # official Senseiver loss
            else:
                loss, _ = objective(out, b["truth"], out.get("base", b["p30q"]), model.head.sigma, city.lmin, city.lmax, lc)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {i}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if float(tc.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip))
            opt.step()
            total, n = total + float(loss) / (b["truth"].numel() if kind == "mse" else 1), n + 1
            amean += float(out["alpha"].mean())
            if smoke and i == 2:
                break
        dt = time.time() - t0
        vm = validation(model, builder, bank, lc, device, kind)
        val = vm["loss"]
        crit = val if select_by == "loss" else -vm["r2_median"]     # lower is better
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.startswith("cuda") else 0.0
        gate = float(model.retr.gate) if getattr(model, "retr", None) is not None else float("nan")
        minutes = (time.time() - t0) / 60
        with open(hist, "a") as f:
            f.write(f"{epoch},{total / max(n, 1):.6f},{val:.6f},{minutes:.2f},{n / dt:.2f},{mem:.3f},{gate:.4f},{amean / max(n, 1):.4f}\n")
        log(f"[train] epoch {epoch:3d} train {total / max(n, 1):.6f} val {val:.6f} {minutes:.1f} min "
            f"{n / dt:.1f} it/s mem {mem:.2f} GB gate {gate:.3f}")
        with open(vm_log, "a") as f:
            f.write(f"{epoch},{val:.6f},{vm['r2_median']:.6f},{vm['r2_pooled']:.6f},{vm['mae_median']:.5f},{int(crit < best)}\n")
        if select_by != "loss":
            log(f"[train]   val R2 median {vm['r2_median']:.5f} pooled {vm['r2_pooled']:.5f}{' *' if crit < best else ''}")
        if crit < best:
            best, best_epoch = crit, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val,
                        "config_hash": cfg.get("_hash"), "feature_stats": builder.stats(),
                        "select_by": select_by, "val_r2_median": vm["r2_median"]}, run_dir / "best.pt.tmp")
            (run_dir / "best.pt.tmp").rename(run_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "epoch": epoch, "best": best,
                    "torch_rng": torch.get_rng_state(), "config_hash": cfg.get("_hash"), "best_epoch": best_epoch},
                   run_dir / "last.pt.tmp")
        (run_dir / "last.pt.tmp").rename(last)
        if epoch + 1 in snapshot_at and (run_dir / "best.pt").exists():
            shutil.copyfile(run_dir / "best.pt", run_dir / f"best_ep{epoch + 1}.pt.tmp")
            (run_dir / f"best_ep{epoch + 1}.pt.tmp").rename(run_dir / f"best_ep{epoch + 1}.pt")
            log(f"[train] snapshot best_ep{epoch + 1}.pt (best val {best:.6f})")
        if patience > 0 and best_epoch >= 0 and epoch - best_epoch >= patience:
            log(f"[train] early stop at epoch {epoch}: no improvement since epoch {best_epoch} ({patience} epochs)")
            break
    log(f"[train] done: best val {best:.6f}")
    return model, builder, best
