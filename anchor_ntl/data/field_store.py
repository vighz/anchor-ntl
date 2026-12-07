"""anchor_ntl/data/field_store.py — one city's nightly radiance stack and strict 30-night prior.

Everything is read from this repo's data_products/ (built by anchor_ntl.eval.track_a_zeroshot
build-fields and anchor_ntl.priors.strict_bank); nothing outside the repo is read.

  data_products/fields/<city>/   data.npy   (T, H, W) float32, log1p then min-max to [0, 1]
                                 mask.npy   (T, H, W) bool, True = valid (clear) radiance
                                 meta.json  normalisation constants (log_lmin, log_lmax)
                                 frame_dates.txt, split_idx.json (train / val / test frames)
                                 last30_test.npy  NASA's shipped 30-night mean, test frames
  data_products/priors/<city>__<norm>/
                                 p_mean30_strict.npy, p_std30_strict.npy  (T, H, W) float32:
                                 mean and sd of each pixel's last 30 clear nights strictly
                                 before t (ANCHOR's "p30"), in the same normalised space

For Columbus these files are bit-identical to the ones ANCHOR was trained on (checked
2026-10-21 against columbus_ntl/cache and dual-encoder-senseiver-ntl/data).
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from anchor_ntl.config import PROJ

DATA_PRODUCTS = PROJ / "data_products"


class FieldStore:
    def __init__(self, city: str = "columbus", prior_norm: str = "columbus",
                 root: Path = DATA_PRODUCTS):
        self.city = city
        self.field_dir = Path(root) / "fields" / city
        self.prior_dir = Path(root) / "priors" / f"{city}__{prior_norm}"
        for d in (self.field_dir, self.prior_dir):
            if not d.is_dir():
                raise FileNotFoundError(f"{d} missing: build it first (see docs/DATA.md)")
        self.meta = json.loads((self.field_dir / "meta.json").read_text())
        self.lmin = float(self.meta["log_lmin"])
        self.lmax = float(self.meta["log_lmax"])

    # ── arrays (memory-mapped, so opening a store is cheap) ───────────────────
    @cached_property
    def data(self):
        return np.load(self.field_dir / "data.npy", mmap_mode="r")

    @cached_property
    def mask(self):
        return np.load(self.field_dir / "mask.npy", mmap_mode="r")

    @cached_property
    def p30(self):
        return np.load(self.prior_dir / "p_mean30_strict.npy", mmap_mode="r")

    @cached_property
    def p_std(self):
        return np.load(self.prior_dir / "p_std30_strict.npy", mmap_mode="r")

    @cached_property
    def dates(self) -> list[str]:
        return [ln.strip()[:10] for ln in
                (self.field_dir / "frame_dates.txt").read_text().splitlines() if ln.strip()]

    @cached_property
    def split(self) -> dict[str, np.ndarray]:
        d = json.loads((self.field_dir / "split_idx.json").read_text())
        return {k: np.asarray(d[k]["idx"], np.int64) for k in ("train", "val", "test")}

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(v) for v in self.data.shape[1:])

    # ── helpers ───────────────────────────────────────────────────────────────
    def available(self, t: int) -> np.ndarray:
        """Flat indices of frame t's valid pixels."""
        return np.where(np.asarray(self.mask[int(t)]).reshape(-1))[0]

    def frame(self, t: int) -> np.ndarray:
        """Frame t's normalised values, flat (a writable copy of the memory map)."""
        return np.array(self.data[int(t)]).reshape(-1)

    def radiance(self, x) -> np.ndarray:
        """Normalised values -> physical radiance (nW cm^-2 sr^-1)."""
        return np.expm1(np.asarray(x) * (self.lmax - self.lmin) + self.lmin)

    def nasa30_test(self) -> dict[int, np.ndarray]:
        """{test frame index: (H*W,) radiance} of NASA's shipped 30-night mean layer."""
        arr = np.load(self.field_dir / "last30_test.npy")
        test = self.split["test"]
        assert arr.shape[0] == test.size
        return {int(t): arr[i].reshape(-1) for i, t in enumerate(test)}
