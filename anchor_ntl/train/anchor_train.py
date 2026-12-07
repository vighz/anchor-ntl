"""anchor_ntl/train/anchor_train.py — train ANCHOR from scratch (plain PyTorch).

The recipe is the one the published checkpoints were trained with
(fusion-prior-ablation-ntl/train_fp.py + its loader chain), written out in one place:

  data      Columbus, CMViT-window split: train <= 2023-03-11 (1,984 usable nights),
            validation 2023-03-12 .. 2024-03-11 (192), test untouched.
  batch     3 training nights; each gets a CMViT cloud mask hiding r ~ U(0.65, 0.85) of its
            2x2 patches; all 3 keep the same number of visible pixels (the smallest of the
            three, subsampled) and 2,048 random hidden pixels are the queries. Every draw is
            keyed on (seed, epoch, batch index), so a batch can be regenerated exactly.
  model     anchor_ntl.model.Anchor; f_p is dropped per query with p = 0.3.
  loss      anchor_ntl.model.loss (log-space recon + anomaly + 0.02 x linear-z).
  optimiser Adam, lr 1e-4, no weight decay, no schedule, 200 epochs, 661 batches/epoch.
  selection validation loss after every epoch on a fixed bank (192 nights x 2 masks x 4,096
            hidden pixels, mask seeds 20231 + 1000*m + t); the lowest wins.

Validation loss detail (kept identical to the original selection rule): recon and anomaly
are pooled over the whole bank (sum B e^2 / sum B); the linear term is the mean of its
per-case values.

Outputs: runs/anchor/<run>/best.pt (clean checkpoint), last.pt (resumable), log.csv.

City fine-tune (``--init``): the architecture and data constants come from the Columbus
checkpoint, its weights are the starting point, and the city's own windows (anchor_ntl/splits.py,
shifted back one year as for Columbus) give the training nights and the validation year. The
starting weights are scored on that validation bank first (logged as epoch -1), so if no
fine-tune epoch beats them, best.pt is the zero-shot model.

    python -m anchor_ntl.train.anchor_train --config configs/anchor.yaml --seed 0 --gpu 0
    python -m anchor_ntl.train.anchor_train --config configs/anchor.yaml --seed 0 --smoke
    python -m anchor_ntl.train.anchor_train --init runs/anchor/<run>/best.pt --city paris --seed 0 --lr 2e-5 --gpu 0
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import csv
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

from anchor_ntl.config import PROJ
from anchor_ntl.data import exo_layers
from anchor_ntl.data.field_store import FieldStore
from anchor_ntl.masks.cmvit_mask import is_visible
from anchor_ntl.model.anchor import Anchor, AnchorConfig
from anchor_ntl.model.checkpoint import load as load_checkpoint, save
from anchor_ntl.model.inputs import AnchorInputs
from anchor_ntl.model.loss import LossConfig, anchor_loss, brightness_weight, linear_z_loss

RUNS = PROJ / "runs" / "anchor"


@dataclass
class TrainConfig:
    city: str = "columbus"
    epochs: int = 200
    lr: float = 1e-4
    batch_frames: int = 3
    batch_pixels: int = 2048
    mask_min: float = 0.65
    mask_max: float = 0.85
    val_masks: int = 2
    val_pixels: int = 4096
    val_mask_seed: int = 20231
    num_workers: int = 6


def read_yaml(path) -> dict:
    """A config file; ``base: <file>`` (relative to this file) is loaded first and the
    sections given here override it key by key (how configs/variants/*.yaml work)."""
    path = Path(path)
    d = yaml.safe_load(path.read_text()) or {}
    if "base" in d:
        merged = read_yaml((path.parent / d.pop("base")).resolve())
        for sec, vals in d.items():
            if isinstance(vals, dict):
                merged.setdefault(sec, {}).update(vals)
            else:
                merged[sec] = vals
        d = merged
    return d


def load_config(path):
    d = read_yaml(path)
    for sec in ("model", "train", "loss"):
        known = {f.name for f in fields({"model": AnchorConfig, "train": TrainConfig,
                                         "loss": LossConfig}[sec])}
        unknown = set(d.get(sec, {})) - known
        if unknown:
            raise ValueError(f"{path}: unknown {sec} keys {sorted(unknown)}")
    m = d.setdefault("model", {})
    for key in ("prior_channels", "query_features"):       # group names -> plane names
        if m.get(key) is not None:
            m[key] = exo_layers.expand(m[key])
    if m.get("query_features") is not None:
        m["n_prior_features"] = len(m["query_features"])
    pick = lambda cls, sec: cls(**{f.name: d.get(sec, {})[f.name] for f in fields(cls)
                                   if f.name in d.get(sec, {})})
    return AnchorConfig.from_dict(d.get("model", {})), pick(TrainConfig, "train"), \
        pick(LossConfig, "loss")


# ── training batches ─────────────────────────────────────────────────────────────────
class TrainBatches(Dataset):
    """Batch ``idx`` of epoch ``self.epoch`` (set by the loop before each epoch)."""

    def __init__(self, inputs: AnchorInputs, tc: TrainConfig, seed: int):
        self.inputs, self.tc, self.seed, self.epoch = inputs, tc, int(seed), 0
        self.store = inputs.store
        self.train = self.store.split["train"]

    def __len__(self):
        return max(1, self.train.size // self.tc.batch_frames)

    def _cloud_split(self, t, rng):
        avail = self.store.available(t)
        ratio = float(self.tc.mask_min + (self.tc.mask_max - self.tc.mask_min) * rng.random())
        vis = is_visible(avail, *self.store.shape, ratio, int(rng.integers(0, 2 ** 31 - 1)))
        return (avail[vis], avail[~vis]) if vis.any() and (~vis).any() else None

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, int(self.epoch), int(idx)])
        frames = self.train[rng.permutation(self.train.size)[:self.tc.batch_frames]].tolist()
        pools = []
        for t in frames:
            sp = self._cloud_split(int(t), rng)
            while sp is None:
                sp = self._cloud_split(int(t), rng)
            pools.append((int(t), *sp))
        n_vis = min(v.size for _, v, _ in pools)
        n_hid = min(self.tc.batch_pixels, min(h.size for _, _, h in pools))
        inp, out = self.inputs, {k: [] for k in ("obs", "prior_image", "query", "fp", "p30",
                                                  "truth", "nbr_idx", "nbr_val", "nbr_p30",
                                                  "nbr_geo")}
        for t, v, h in pools:
            vis = v[rng.permutation(v.size)[:n_vis]]
            hid = h[rng.permutation(h.size)[:n_hid]]
            out["obs"].append(inp.obs_tokens(t, vis))
            out["prior_image"].append(torch.from_numpy(inp.prior_image(t)))
            out["query"].append(torch.as_tensor(hid, dtype=torch.long))
            out["fp"].append(torch.from_numpy(inp.prior_features(t, hid)))
            out["p30"].append(torch.from_numpy(inp.p30(t, hid)))
            out["truth"].append(torch.from_numpy(self.store.frame(t)[hid][:, None]))
            if inp.cfg.retrieval_k:
                for k, a in zip(("nbr_idx", "nbr_val", "nbr_p30", "nbr_geo"),
                                inp.neighbours(t, vis, hid)):
                    out[k].append(torch.from_numpy(a))
        return {k: torch.stack(v) for k, v in out.items() if v}


def forward(model: Anchor, b: dict, device):
    b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    latent = model.encode(b["obs"], b["prior_image"])
    tok = None
    if model.cfg.retrieval_k:
        tok = AnchorInputs.tokens(model, b["nbr_idx"], b["nbr_val"], b["nbr_p30"], b["nbr_geo"])
    out = model.decode(latent, b["query"], b.get("fp"), b["p30"], tok)
    return out, b


# ── validation bank and loss ─────────────────────────────────────────────────────────
def validation_bank(store: FieldStore, tc: TrainConfig):
    """Fixed validation cases; depends only on the frame and the mask number."""
    bank = []
    for t in store.split["val"].tolist():
        avail = store.available(t)
        if avail.size < 64:
            continue
        for m in range(tc.val_masks):
            vis = is_visible(avail, *store.shape, 0.75, tc.val_mask_seed + 1000 * m + t)
            v, h = avail[vis], avail[~vis]
            if v.size < 8 or h.size < 64:
                continue
            if h.size > tc.val_pixels:
                h = h[np.random.default_rng([tc.val_mask_seed, t, m]).permutation(h.size)
                      [:tc.val_pixels]]
            bank.append((t, v, h))
    return bank


@torch.no_grad()
def validation_loss(model: Anchor, inputs: AnchorInputs, bank, lc: LossConfig, device):
    model.eval()
    c = model.cfg
    sB = sR = sA = sL = 0.0
    for t, vis, hid in bank:
        latent = model.encode(inputs.obs_tokens(t, vis)[None].to(device),
                              torch.from_numpy(inputs.prior_image(t))[None].to(device))
        tok = None
        if c.retrieval_k:
            tok = AnchorInputs.tokens(model, *(torch.from_numpy(a)[None].to(device)
                                               for a in inputs.neighbours(t, vis, hid,
                                                                          cKDTree(inputs.rowcol[vis]))))
        fp = torch.from_numpy(inputs.prior_features(t, hid))[None].to(device) if c.n_prior_features else None
        p30 = torch.from_numpy(inputs.p30(t, hid))[None].to(device)
        q = torch.as_tensor(hid, dtype=torch.long)[None].to(device)
        out = model.decode(latent, q, fp, p30, tok)
        truth = torch.from_numpy(inputs.store.frame(t)[hid][:, None])[None].to(device)
        B = brightness_weight(truth, c.log_lmin, c.log_lmax)
        sB += float(B.sum())
        sR += float((B * (out["y"] - truth) ** 2).sum())
        sA += float((B * (c.sigma_anom * out["r"] - (truth - p30)) ** 2).sum())
        if lc.lin_weight:
            sL += float(linear_z_loss(out["y"], truth, c.log_lmin, c.log_lmax, lc.huber_delta))
    model.train()
    return (sR + lc.lambda_anom * sA) / (sB + 1e-8) + lc.lin_weight * sL / max(len(bank), 1)


# ── loop ─────────────────────────────────────────────────────────────────────────────
def train(mc: AnchorConfig, tc: TrainConfig, lc: LossConfig, seed: int, device, run: str,
          smoke=False, init=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    store = FieldStore(tc.city)
    inputs = AnchorInputs(store, mc)
    model = Anchor(mc).to(device)
    if init:
        model.load_state_dict(load_checkpoint(init)[0].state_dict(), strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr)
    data = TrainBatches(inputs, tc, seed)
    bank = validation_bank(store, tc)
    if smoke:
        bank = bank[:4]
    out_dir = RUNS / run
    out_dir.mkdir(parents=True, exist_ok=True)
    start, best = 0, float("inf")
    if (out_dir / "last.pt").exists():                       # resume
        ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optim"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"[train] resumed {run} at epoch {start} (best val {best:.6f})", flush=True)
    print(f"[train] {run}: {tc.city}, {model.n_params} params, {len(data)} batches/epoch, "
          f"{len(bank)} validation cases, device {device}" + (f", from {init}" if init else ""),
          flush=True)
    log = out_dir / "log.csv"
    if not log.exists():
        log.write_text("epoch,train_loss,val_loss,minutes\n")
    provenance = {"run": run, "seed": seed, "city": tc.city, "init": str(init) if init else None,
                  "train": vars(tc), "loss": vars(lc)}
    if init and start == 0 and best == float("inf"):              # the starting point
        best = validation_loss(model, inputs, bank, lc, device)
        with open(log, "a") as f:
            f.write(f"-1,,{best:.6f},0\n")
        print(f"[train] starting weights: val {best:.6f}", flush=True)
        save(model, out_dir / "best.pt", dict(provenance, epoch=-1, val_loss=best))
    for epoch in range(start, 1 if smoke else tc.epochs):
        t0, data.epoch = time.time(), epoch
        loader = DataLoader(data, batch_size=None, shuffle=True, pin_memory=True,
                            num_workers=0 if smoke else tc.num_workers)
        model.train()
        total, n = 0.0, 0
        for i, b in enumerate(loader):
            out, b = forward(model, b, device)
            loss, _ = anchor_loss(out, b["truth"], b["p30"], mc.sigma_anom, mc.log_lmin,
                                  mc.log_lmax, lc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, n = total + float(loss), n + 1
            if smoke and i == 2:
                break
        val = validation_loss(model, inputs, bank, lc, device)
        minutes = (time.time() - t0) / 60
        with open(log, "a") as f:
            f.write(f"{epoch},{total / max(n, 1):.6f},{val:.6f},{minutes:.2f}\n")
        print(f"[train] epoch {epoch:3d}  train {total / max(n, 1):.6f}  val {val:.6f}  "
              f"{minutes:.1f} min", flush=True)
        if val < best:
            best = val
            save(model, out_dir / "best.pt", dict(provenance, epoch=epoch, val_loss=val))
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "epoch": epoch,
                    "best": best, "torch_rng": torch.get_rng_state()}, out_dir / "last.pt")
    print(f"[train] done: best val {best:.6f} -> {out_dir / 'best.pt'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Train ANCHOR from scratch.")
    ap.add_argument("--config", default=str(PROJ / "configs" / "anchor.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--run", default=None, help="run name (default: <config>_seed<k>)")
    ap.add_argument("--smoke", action="store_true", help="3 batches + 4 validation cases")
    ap.add_argument("--init", default=None, help="fine-tune from this checkpoint (its config)")
    ap.add_argument("--city", default=None, help="train on this city (default: the config's)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    mc, tc, lc = load_config(a.config)
    if a.init:
        mc = load_checkpoint(a.init)[0].cfg
    if a.city:
        tc.city = a.city
    if a.epochs:
        tc.epochs = a.epochs
    if a.lr:
        tc.lr = a.lr
    device = f"cuda:{a.gpu}" if a.gpu is not None else "cpu"
    run = a.run or f"{Path(a.config).stem}_seed{a.seed}" + ("_smoke" if a.smoke else "")
    train(mc, tc, lc, a.seed, device, run, smoke=a.smoke, init=a.init)


if __name__ == "__main__":
    main()
