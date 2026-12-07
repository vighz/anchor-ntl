"""anchor_ntl/data/dist_match.py — city normalisation for zero-shot ANCHOR ("dist match").

ANCHOR's analogue of CMViT's city-specific mean/std (CMViT Table 4): one affine map per city,
v' = a + b * v in the model's log1p-minmax space, that moves the city's finite training-window
pixels onto the Columbus distribution (frozen/dist_match_ref.json: mu, sd). Tonight's values,
p30 and p_std are mapped; predictions are mapped back with (y - a) / b.

Same definition as the first implementation (anchor_ntl/methods/anchor_variants.city_affine,
used for track A on 2026-10-19): every ~len/400-th training night, all its finite pixels.
"""
from __future__ import annotations

import json

import numpy as np

from anchor_ntl.config import FROZEN
from anchor_ntl.data.field_store import FieldStore

REF = FROZEN / "dist_match_ref.json"


def city_affine(store: FieldStore) -> tuple[float, float, dict]:
    ref = json.loads(REF.read_text())
    tr = store.split["train"]
    v = np.concatenate([np.asarray(store.data[t])[np.asarray(store.mask[t])]
                        for t in tr[::max(1, len(tr) // 400)]])
    mu, sd = float(v.mean()), float(v.std())
    b = np.float32(ref["sd"] / sd)
    a = np.float32(ref["mu"] - b * mu)
    return a, b, dict(mu=mu, sd=sd)


class _Mapped:
    """store.p30 / store.p_std seen through v -> a + b * v (or b * v for a spread)."""

    def __init__(self, arr, a, b):
        self.arr, self.a, self.b = arr, a, b
        self.shape = arr.shape

    def __getitem__(self, t):
        return (self.a + self.b * np.asarray(self.arr[t])).astype(np.float32)


class DistMatchedStore(FieldStore):
    """A FieldStore whose values, p30 and p_std are mapped onto the Columbus distribution."""

    def __init__(self, city: str, **kw):
        super().__init__(city, **kw)
        self.a, self.b, self.stats = city_affine(FieldStore(city, **kw))
        print(f"[dist_match] {city}: mu/sd {self.stats} -> a {self.a:.5f}, b {self.b:.5f}",
              flush=True)

    @property
    def p30(self):
        return _Mapped(super().p30, self.a, self.b)

    @property
    def p_std(self):
        return _Mapped(super().p_std, np.float32(0.0), self.b)

    def frame(self, t):
        t = int(t)
        v = np.array(self.data[t]).reshape(-1)
        return np.where(np.asarray(self.mask[t]).reshape(-1), self.a + self.b * v, 0.0
                        ).astype(np.float32)

    def unmap(self, y):
        return (np.asarray(y, np.float32) - self.a) / self.b
