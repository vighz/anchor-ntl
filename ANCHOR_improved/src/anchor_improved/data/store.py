"""anchor_improved/data/store.py — one city's NTL stack, strict prior and history, read-only.

Wraps the established FieldStore (anchor-ntl/anchor_ntl/data/field_store.py) so the radiance
normalisation, valid mask, strict P30 and split are exactly the benchmark's. Adds:

  * calendar-night history: ``history(t, T, past_only)`` -> frame index per night (or -1 when
    the calendar date has no product tile) and its day offset from the target night;
  * the as-of prior reliability channels built by scripts/make_p30_asof.py;
  * metric pixel geometry (latitude-correct km per pixel).

Contract (verified in reports/repo_contract.md): data.npy = log1p(radiance) min-max scaled to
[0, 1] with Columbus constants, invalid pixels stored as 0 -> the boolean mask MUST be used;
mask.npy = finite VNP46A2 DNB_BRDF-Corrected_NTL radiance (the track-A truth definition);
p_mean30_strict = mean of the last 30 finite observations strictly before t.

Paper model (S20E2s) reads the fields (data, mask), the strict P30, the strict-clear QA plane
(the retrieval tokens' QA bit) and the calendar history. It does not use the as-of channels
(cache/p30_asof), the lunar series or the radiance_norm cache.
"""
from __future__ import annotations

import json
from datetime import date
from functools import cached_property

import numpy as np

from anchor_improved.paths import CACHE, DATA_PRODUCTS, use_anchor_ntl

use_anchor_ntl()
from anchor_ntl.data.field_store import FieldStore  # noqa: E402  (read-only import)

KM_PER_DEG = 111.19492664455873       # mean Earth radius 6371.0088 km
RES_DEG = 1.0 / 240.0                 # 15 arc-seconds
# (top, left) of each city's 224 x 224 15" tile, read from its VNP46A2 GeoTIFF transform (EPSG:4326)
GRIDS = {"columbus": (40.46666666666666, -83.46666666666667), "phoenix": (33.916666666666664, -112.4875),
         "dfw": (33.36666666666666, -97.4875), "cairo": (30.5125, 30.770833333333332),
         "paris": (49.324999999999996, 1.8875), "xian": (34.80833333333333, 108.47083333333333)}


class CityData:
    def __init__(self, city: str = "columbus"):
        self.city = city
        self.fs = FieldStore(city)
        self.H, self.W = self.fs.shape
        self.lmin, self.lmax = self.fs.lmin, self.fs.lmax
        self.dates = self.fs.dates
        self.day = np.array([date.fromisoformat(d).toordinal() for d in self.dates], np.int64)
        self.frame_of_day = {int(d): i for i, d in enumerate(self.day)}
        self.split = self.fs.split
        # pixel-centre latitude per row and km per pixel (dy const, dx shrinks with cos(lat))
        top, left = GRIDS[city]
        self.lat = top - (np.arange(self.H) + 0.5) * RES_DEG
        self.lon = left + (np.arange(self.W) + 0.5) * RES_DEG
        self.km_dy = RES_DEG * KM_PER_DEG
        self.km_dx_row = (RES_DEG * KM_PER_DEG * np.cos(np.deg2rad(self.lat))).astype(np.float32)

    # ── arrays ──────────────────────────────────────────────────────────────────────
    @property
    def data(self):
        return self.fs.data

    @property
    def mask(self):
        return self.fs.mask

    @property
    def p30(self):
        return self.fs.p30

    @property
    def p_std(self):
        return self.fs.p_std

    def frame(self, t):
        return np.asarray(self.fs.data[int(t)], np.float32)

    def valid(self, t):
        return np.asarray(self.fs.mask[int(t)], bool)

    def available(self, t):
        return self.fs.available(t)

    def radiance(self, x):
        return self.fs.radiance(x)

    # ── history ─────────────────────────────────────────────────────────────────────
    def history(self, t: int, T: int, past_only: bool = False):
        """Frame indices (-1 = no tile that night) and day offsets (<= 0) of the T nights
        used by E1: [t, t-1d, ..., t-(T-1)d] or, past_only, [t-1d, ..., t-Td]."""
        d0 = int(self.day[int(t)])
        start = 1 if past_only else 0
        offs = np.arange(start, start + T)
        idx = np.array([self.frame_of_day.get(d0 - int(o), -1) for o in offs], np.int64)
        return idx, -offs.astype(np.float32)

    # ── as-of prior reliability channels ────────────────────────────────────────────
    @cached_property
    def p30_asof(self):
        """{name: (n_target, H, W) float16 memmap}, {frame: row} — from cache/p30_asof."""
        d = CACHE / "p30_asof" / self.city
        if not (d / "frames.npy").exists():
            src = CACHE / "p30_asof" / f"{self.city}.npz"
            if not src.exists():
                raise FileNotFoundError(f"{src} missing: run scripts/make_p30_asof.py")
            z = np.load(src)
            d.mkdir(parents=True, exist_ok=True)
            for k in z.files:
                np.save(d / f"{k}.npy", z[k])
        frames = np.load(d / "frames.npy")
        arrs = {p.stem: np.load(p, mmap_mode="r") for p in d.glob("p30_*.npy")}
        return arrs, {int(f): i for i, f in enumerate(frames)}

    def asof(self, name: str, t: int) -> np.ndarray:
        arrs, row = self.p30_asof
        if int(t) not in row:
            raise KeyError(f"frame {t} is not a target frame of the as-of cache")
        return np.asarray(arrs[name][row[int(t)]], np.float32)

    @cached_property
    def qf(self):
        """QF bit-planes, decompressed ONCE (npz members are re-inflated on every access)."""
        src = DATA_PRODUCTS / f"qf_{self.city}.npz"
        if not src.exists():                       # OSC mirror holds Columbus only: read-only copy in our cache
            src = CACHE / "qf" / f"qf_{self.city}.npz"
        z = np.load(src)
        return {k: z[k] for k in ("finite", "strict", "snow", "dates")}

    def qf_plane(self, name: str, t: int) -> np.ndarray:
        bits = np.unpackbits(self.qf[name][int(t)])[: self.H * self.W]
        return bits.reshape(self.H, self.W).astype(np.float32)

    @cached_property
    def lunar(self) -> np.ndarray:
        """Tile-mean lunar irradiance per frame (VNP46A2 QF extraction; NaN = not recorded).
        Read from cache/features/lunar_<city>.npy when present (built from the CSV below)."""
        cached = CACHE / "features" / f"lunar_{self.city}.npy"
        if cached.exists():
            return np.load(cached)
        import csv
        # the CSV lists every calendar day (frames exist only for days with a tile): key by date
        rows = {r["date"]: r["lunar_mean"] for r in csv.DictReader(open(DATA_PRODUCTS / f"qf_{self.city}_dates.csv"))}
        return np.array([float(rows[d]) if rows.get(d, "") != "" else np.nan for d in self.dates], np.float32)

    def radiance_stats(self) -> tuple[float, float]:
        """City radiance statistics for data.radiance_norm = city (CMViT-style city normalisation,
        manuscript p.16 rule: all finite pixels of training scenes with < 80 % missing), in the
        store's normalised log space. every (n // 400)-th such scene (>= 400). Cached in
        cache/radiance_norm/<city>.json. -> (mean, sd)."""
        p = CACHE / "radiance_norm" / f"{self.city}.json"
        if p.exists():
            d = json.loads(p.read_text())
            return float(d["mean"]), float(d["sd"])
        tr = [int(t) for t in self.split["train"] if self.valid(t).mean() > 0.2]
        sel = tr[:: max(1, len(tr) // 400)]
        v = np.concatenate([self.frame(t)[self.valid(t)] for t in sel]).astype(np.float64)
        mean, sd = float(v.mean()), float(v.std())
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"mean": mean, "sd": sd, "n_scenes": len(sel), "n_eligible": len(tr),
                                 "n_pixels": int(v.size), "space": "log1p min-max (store)",
                                 "rule": "finite pixels, train scenes with < 80 % missing"}, indent=2))
        return mean, sd

    def split_meta(self) -> dict:
        return json.loads((self.fs.field_dir / "split_idx.json").read_text())
