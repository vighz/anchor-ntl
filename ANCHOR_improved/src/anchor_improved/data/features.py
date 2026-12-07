"""anchor_improved/data/features.py — named auxiliary channels (E2 maps) and query covariates.

Channel names are resolved through a manifest (configs/schemas/features.yaml); model code never
hard-codes channel positions. Three kinds of source:

  dynamic prior  depends on the target night t, strictly < t (store + cache/p30_asof)
  static         one map per city (cache/features/static_<city>.npz, built by the geo scripts)
  weather / QA   per target night (cache/features/weather_<city>.npz + VIIRS QF), sampled at
                 query pixels

A channel whose source has not been built raises FileNotFoundError naming the build script —
never a silent zero. Standardisation statistics are fitted on TRAIN target nights only
(dynamic) or on the static map itself (static: no temporal split applies) and are saved with
the run (``FeatureSet.stats``).

Paper model (S20E2s): the channel list is ["p30"] for both E2 and the E1 early-concat input.
Its standardiser is fitted on 48 random training nights (rng seed 0): mean 0.1472726,
sd 0.1241154, stored in each checkpoint's feature_stats. The same-input variant uses
["last30"] fitted on all training nights (data.feature_fit_nights: 0).
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

from anchor_improved.data.store import CityData
from anchor_improved.paths import CACHE, CONFIGS

SCHEMA = CONFIGS / "schemas" / "features.yaml"


def schema() -> dict:
    return yaml.safe_load(SCHEMA.read_text())


def expand(names) -> list[str]:
    """Group names -> channel names (order preserved, duplicates removed)."""
    groups = schema()["groups"]
    out = []
    for n in names:
        for c in (expand(groups[n]) if n in groups else [n]):
            if c not in out:
                out.append(c)
    return out


DYNAMIC = {"p30", "p_std30", "p30_mad", "p30_age", "p30_span", "p30_count", "p30_qfrac", "aux_all_wx", "last30"}
PRIOR_CH = {"aux_aef", "aux_osmpop", "aux_all", "aux_all_wx", "last30"}
QA = {"snow_flag", "snow_tile_frac", "lunar", "moon_down"}


class FeatureSet:
    def __init__(self, city: CityData, names, stats: dict | None = None, fit_nights: int = 48):
        """fit_nights: train nights sampled (rng 0) to fit the dynamic standardisers; <= 0 = all train nights."""
        self.city = city
        self.names = list(names)
        self.fit_nights = int(fit_nights)
        self._priors = {}
        kinds = schema()["channels"]
        for n in self.names:
            if n not in kinds:
                raise KeyError(f"channel {n!r} not in {SCHEMA}")
        self.stats = stats if stats is not None else self._fit()

    # ── raw planes ──────────────────────────────────────────────────────────────────
    @cached_property
    def static(self) -> dict:
        p = CACHE / "features" / f"static_{self.city.city}.npz"
        if not p.exists():
            return {}
        z = np.load(p, allow_pickle=False)
        return {str(n): z["stack"][i] for i, n in enumerate(z["names"])}

    def raw(self, name: str, t: int) -> np.ndarray:
        c = self.city
        if name == "p30":
            return np.asarray(c.p30[t], np.float32)
        if name in PRIOR_CH:
            if name not in self._priors:
                from anchor_improved.data.priors import PriorBank
                self._priors[name] = PriorBank(c, name)
            return self._priors[name](t)
        if name == "p_std30":
            return np.asarray(c.p_std[t], np.float32)
        if name in DYNAMIC:
            base = {"p30_mad": "p30_mad", "p30_age": "p30_age_days", "p30_span": "p30_span_days",
                    "p30_count": "p30_count", "p30_qfrac": "p30_qfrac"}[name]
            v = c.asof(base, t)
            if name in ("p30_age", "p30_span"):
                v = np.log1p(np.maximum(v, 0))
            elif name == "p30_count":
                v = v / 30.0
            return v
        if name in self.static:
            return np.asarray(self.static[name], np.float32)
        src = schema()["channels"][name]["source"]
        raise FileNotFoundError(f"channel {name!r} not built ({src}); run the matching "
                                f"ANCHOR_improved/scripts/build_*.py first")

    def _fit(self) -> dict:
        tr = self.city.split["train"]
        if self.fit_nights <= 0:
            return self._fit_all(tr)
        sample = tr[np.random.default_rng(0).permutation(tr.size)[:self.fit_nights]]
        stats = {}
        for n in self.names:
            if n in DYNAMIC:
                v = np.stack([self.raw(n, int(t)) for t in sample])
            else:
                v = self.raw(n, int(sample[0]))
            v = v[np.isfinite(v)]
            stats[n] = (float(v.mean()), float(v.std() + 1e-6))
        return stats

    def _fit_all(self, tr) -> dict:
        """Every train night, streamed in float64 (same mean / population sd + 1e-6 as _fit)."""
        stats = {}
        for n in self.names:
            nights = tr.tolist() if n in DYNAMIC else [int(tr[0])]
            cnt, s, ss = 0, 0.0, 0.0
            for t in nights:
                v = np.asarray(self.raw(n, int(t)), np.float64)
                v = v[np.isfinite(v)]
                cnt, s, ss = cnt + v.size, s + float(v.sum()), ss + float((v * v).sum())
            m = s / cnt
            stats[n] = (float(m), float(np.sqrt(max(ss / cnt - m * m, 0.0)) + 1e-6))
        return stats

    def stack(self, t: int) -> np.ndarray:
        """(C, H, W) standardised; non-finite (pixel never observed before t) -> 0."""
        out = np.empty((len(self.names), self.city.H, self.city.W), np.float32)
        for i, n in enumerate(self.names):
            m, s = self.stats[n]
            v = (self.raw(n, t) - m) / s
            out[i] = np.where(np.isfinite(v), v, 0.0)
        return out


class QueryCovariates:
    """Per-query weather / QA covariates of a target night, plus availability flags."""

    def __init__(self, city: CityData, names, stats: dict | None = None):
        self.city, self.names = city, list(names)
        self.era5 = [n for n in self.names if n not in QA]
        self.stats = stats if stats is not None else self._fit()

    @cached_property
    def weather(self):
        p = CACHE / "features" / f"weather_{self.city.city}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run ANCHOR_improved/scripts/build_weather.py")
        z = np.load(p)
        return {"vars": [str(v) for v in z["vars"]], "values": z["values"], "avail": z["avail"],
                "lat": z["lat"], "lon": z["lon"]}

    def _plane_vals(self, name, t, rows, cols):
        c = self.city
        if name == "snow_flag":
            return c.qf_plane("snow", t)[rows, cols]
        if name == "snow_tile_frac":
            return np.full(rows.size, c.qf_plane("snow", t).mean(), np.float32)
        if name == "lunar":
            return np.full(rows.size, np.log1p(c.lunar[t]), np.float32)
        if name == "moon_down":
            return np.full(rows.size, float(c.lunar[t] <= 0.5), np.float32)
        w = self.weather
        j = w["vars"].index(name)
        grid = w["values"][t, :, :, j]                  # (ny, nx) ERA5-Land points, north first
        # bilinear in lat/lon between the coarse points (does NOT add physical resolution)
        la, lo = c.lat[rows], c.lon[cols]
        fy = np.clip((w["lat"][0] - la) / (w["lat"][0] - w["lat"][-1]) * (len(w["lat"]) - 1), 0, len(w["lat"]) - 1)
        fx = np.clip((lo - w["lon"][0]) / (w["lon"][-1] - w["lon"][0]) * (len(w["lon"]) - 1), 0, len(w["lon"]) - 1)
        y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
        y1, x1 = np.minimum(y0 + 1, len(w["lat"]) - 1), np.minimum(x0 + 1, len(w["lon"]) - 1)
        wy, wx = fy - y0, fx - x0
        return ((1 - wy) * (1 - wx) * grid[y0, x0] + (1 - wy) * wx * grid[y0, x1]
                + wy * (1 - wx) * grid[y1, x0] + wy * wx * grid[y1, x1]).astype(np.float32)

    def _fit(self):
        tr = self.city.split["train"]
        sample = tr[np.random.default_rng(1).permutation(tr.size)[:400]]
        rr = np.random.default_rng(2).integers(0, self.city.H, 64)
        cc = np.random.default_rng(3).integers(0, self.city.W, 64)
        stats = {}
        for n in self.names:
            v = np.concatenate([self._plane_vals(n, int(t), rr, cc) for t in sample])
            v = v[np.isfinite(v)]
            stats[n] = (float(v.mean()), float(v.std() + 1e-6)) if v.size else (0.0, 1.0)
        return stats

    def dim(self) -> int:
        return len(self.names) + (1 if self.era5 else 0)

    def __call__(self, t: int, flat_idx: np.ndarray) -> np.ndarray:
        rows, cols = np.divmod(np.asarray(flat_idx), self.city.W)
        cols_out = []
        avail = 1.0
        if self.era5:
            avail = float(self.weather["avail"][t])
        for n in self.names:
            m, s = self.stats[n]
            if n in QA:
                v = (self._plane_vals(n, t, rows, cols) - m) / s
            elif avail > 0:
                v = (self._plane_vals(n, t, rows, cols) - m) / s
            else:
                v = np.zeros(rows.size, np.float32)     # unavailable: flag below, not a measurement
            cols_out.append(np.where(np.isfinite(v), v, 0.0))
        if self.era5:
            cols_out.append(np.full(rows.size, avail, np.float32))
        return np.stack(cols_out, 1).astype(np.float32)


def save_stats(path: Path, **stats):
    Path(path).write_text(json.dumps(stats, indent=2))
