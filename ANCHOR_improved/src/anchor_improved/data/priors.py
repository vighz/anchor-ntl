"""anchor_improved/data/priors.py — the anchor prior of a target night, by name.

``p30`` is the established strict P30 (FieldStore). Every other name is a map built by
scripts/build_aux_priors.py in cache/priors/<city>_<name>.npy: (H, W) for a static prior, or
(n, H, W) rows over <city>_frames.npy for a per-night one. All are in the store's normalised
log space, so they are drop-in replacements for P30 wherever the model uses it.

``last30`` is CMViT's shipped 30-observation composite (linear mean of the last 30 MQF = 0
observations strictly before t), built by scripts/build_last30_prior.py (ANCHOR_composite).

Paper model (S20E2s): data.prior = p30. The same-input variant (ANCHOR_composite): last30.
"""
from __future__ import annotations

import numpy as np

from anchor_improved.paths import CACHE

AUX_PRIORS = ("aux_aef", "aux_osmpop", "aux_all", "aux_all_wx", "const")
COMPOSITE_PRIORS = ("last30",)
BUILDER = {n: "build_aux_priors.py" for n in AUX_PRIORS} | {"last30": "build_last30_prior.py"}


class PriorBank:
    def __init__(self, city, name: str):
        self.c, self.name = city, name
        if name == "p30":
            return
        if name not in AUX_PRIORS + COMPOSITE_PRIORS:
            raise KeyError(f"unknown prior {name!r}")
        p = CACHE / "priors" / f"{city.city}_{name}.npy"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run ANCHOR_improved/scripts/{BUILDER[name]} --city {city.city}")
        self.arr = np.load(p, mmap_mode="r")
        self.row = None
        if self.arr.ndim == 3:
            frames = np.load(CACHE / "priors" / f"{city.city}_frames.npy")
            self.row = {int(f): i for i, f in enumerate(frames)}
        else:
            self.static = np.asarray(self.arr, np.float32)

    def __call__(self, t: int) -> np.ndarray:
        if self.name == "p30":
            return np.asarray(self.c.p30[int(t)], np.float32)
        if self.row is None:
            return self.static
        if int(t) not in self.row:
            raise KeyError(f"frame {t} has no {self.name} prior row")
        return np.asarray(self.arr[self.row[int(t)]], np.float32)
