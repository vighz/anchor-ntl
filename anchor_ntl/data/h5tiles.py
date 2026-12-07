"""anchor_ntl/data/h5tiles.py — read raw VNP46A2 HDF5 tiles onto a city's 224x224 grid.

The per-city GeoTIFFs under <NTL_ROOT>/<City>/<year>/ carry only radiance, the NASA
gap-filled layer, Latest_High_Quality_Retrieval and Mandatory_Quality_Flag. QF_Cloud_Mask,
DNB_Lunar_Irradiance and Snow_Flag exist only in the raw tiles under h5_tiles/<year>/, so
the real-cloud mask bank and the lunar/snow strata are read from here.

Black Marble linear-lat/lon grid: 10 deg tiles of 2400 x 2400 px (1/240 deg), tile h = column
from -180 E, v = row from +90 N. A city window may straddle tiles (Columbus at 40 N, Cairo at
30 N), so windows are mosaicked pixel-exactly (offsets are asserted to be integers).
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import h5py
import numpy as np
import rasterio

NTL_ROOT = "<NTL_ROOT>"
H5_ROOT = f"{NTL_ROOT}/h5_tiles"
PX = 1.0 / 240.0
TILE = 2400

CITY_DIRS = {"columbus": "Columbus", "phoenix": "Phoenix", "dfw": "Dallas-Fort Worth",
             "cairo": "Cairo", "paris": "Paris", "xian": "西安"}

GROUP = {"001": "HDFEOS/GRIDS/VNP_Grid_DNB/Data Fields",
         "002": "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields"}

LAYERS = ["DNB_BRDF-Corrected_NTL", "Gap_Filled_DNB_BRDF-Corrected_NTL",
          "Latest_High_Quality_Retrieval", "Mandatory_Quality_Flag", "QF_Cloud_Mask",
          "Snow_Flag", "DNB_Lunar_Irradiance"]


@dataclass(frozen=True)
class Window:
    left: float
    top: float
    h: int
    w: int


@lru_cache(None)
def city_window(city: str) -> Window:
    """The city's grid, read from one of its own GeoTIFFs (never hard-coded)."""
    f = sorted(glob.glob(f"{NTL_ROOT}/{CITY_DIRS[city]}/2024/DNB_BRDF-Corrected_NTL/*.tif"))[0]
    with rasterio.open(f) as r:
        t = r.transform
        assert abs(t.a - PX) < 1e-9 and abs(t.e + PX) < 1e-9, f"{city}: not a 15'' grid"
        return Window(left=t.c, top=t.f, h=r.height, w=r.width)


def _tiles_for(win: Window):
    """[(h, v, row0_in_tile, col0_in_tile, row0_in_win, col0_in_win, nrows, ncols)]"""
    gx0 = (win.left + 180.0) / PX
    gy0 = (90.0 - win.top) / PX
    assert abs(gx0 - round(gx0)) < 1e-4 and abs(gy0 - round(gy0)) < 1e-4, "grid misaligned"
    gx0, gy0 = int(round(gx0)), int(round(gy0))
    out = []
    for gy in range(gy0 // TILE, (gy0 + win.h - 1) // TILE + 1):
        for gx in range(gx0 // TILE, (gx0 + win.w - 1) // TILE + 1):
            r0 = max(gy0, gy * TILE); r1 = min(gy0 + win.h, (gy + 1) * TILE)
            c0 = max(gx0, gx * TILE); c1 = min(gx0 + win.w, (gx + 1) * TILE)
            out.append((gx, gy, r0 - gy * TILE, c0 - gx * TILE, r0 - gy0, c0 - gx0,
                        r1 - r0, c1 - c0))
    return out


def tiles_needed(city: str):
    return [f"h{h:02d}v{v:02d}" for h, v, *_ in _tiles_for(city_window(city))]


def tile_path(d: date, tile: str, collection: str = "001"):
    doy = d.timetuple().tm_yday
    hits = glob.glob(f"{H5_ROOT}/{d.year}/VNP46A2.A{d.year}{doy:03d}.{tile}.{collection}.*.h5")
    return sorted(hits)[-1] if hits else None       # latest production if reprocessed


def read_layers(city: str, d: date, layers=LAYERS, collection: str = "001"):
    """{layer: raw integer/float array (H, W)} on the city grid, fill values preserved.
    Returns None if any needed tile is missing for that date."""
    win = city_window(city)
    parts = _tiles_for(win)
    paths = [tile_path(d, f"h{h:02d}v{v:02d}", collection) for h, v, *_ in parts]
    if any(p is None for p in paths):
        return None
    out = {}
    for p, (_, _, rt, ct, rw, cw, nr, nc) in zip(paths, parts):
        with h5py.File(p, "r") as f:
            g = f[GROUP[collection]]
            for L in layers:
                ds = g[L]
                if L not in out:
                    fill = ds.attrs["_FillValue"][0]
                    out[L] = np.full((win.h, win.w), fill, dtype=ds.dtype)
                out[L][rw:rw + nr, cw:cw + nc] = ds[rt:rt + nr, ct:ct + nc]
    return out


def radiance(raw: np.ndarray, collection: str = "001") -> np.ndarray:
    """Physical radiance (nW cm^-2 sr^-1), NaN at fill."""
    if collection == "001":
        x = raw.astype(np.float32) * 0.1
        x[raw == 65535] = np.nan
    else:
        x = raw.astype(np.float32).copy()
        x[np.isclose(raw, -999.9)] = np.nan
    return x


# ── QF decoding (bit layout identical in C1 and C2 for bits 0-10) ──────────────────────
def qf_bits(qf: np.ndarray) -> dict:
    qf = qf.astype(np.uint32)
    return dict(fill=qf == 65535,
                day=(qf & 1).astype(bool),
                land_water=(qf >> 1) & 0b111,
                cm_quality=(qf >> 4) & 0b11,          # 0 poor .. 3 high
                cloud_conf=(qf >> 6) & 0b11,          # 0 confident clear .. 3 confident cloudy
                shadow=((qf >> 8) & 1).astype(bool),
                cirrus=((qf >> 9) & 1).astype(bool),
                snow=((qf >> 10) & 1).astype(bool))


def mqf_high_quality(mqf: np.ndarray, collection: str) -> np.ndarray:
    """C1 (User Guide v1.x): 0 HQ persistent, 1 HQ ephemeral, 2 poor, 255 fill.
    C2 (User Guide C2.0): 0 HQ, 1 poor/outlier, 2-5 poor (solar zenith/eclipse/aurora/glint)."""
    return (mqf <= 1) if collection == "001" else (mqf == 0)


def strict_clear(layers: dict, collection: str = "001") -> np.ndarray:
    """Strict clear = confident clear AND high-quality MQF AND no cirrus AND radiance not fill.
    (cloud-mask quality bits are recorded as a stratum, not used in the definition.)"""
    b = qf_bits(layers["QF_Cloud_Mask"])
    rad = radiance(layers["DNB_BRDF-Corrected_NTL"], collection)
    return ((b["cloud_conf"] == 0) & ~b["cirrus"] & ~b["fill"]
            & mqf_high_quality(layers["Mandatory_Quality_Flag"], collection)
            & np.isfinite(rad))
