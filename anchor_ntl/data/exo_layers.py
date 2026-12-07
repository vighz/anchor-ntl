"""anchor_ntl/data/exo_layers.py — static daytime layers (Sentinel-2 NDVI, AlphaEarth PCA-16).

These are single (H, W) maps per city, built before the test year, that a variant can feed
ANCHOR next to its p30 inputs: as extra encoder-2 channels or as pixel-question features.

  data_products/exo/<city>/layers.npz   layers (C, H, W) float32, ALREADY standardised
                                        channels (C,) plane names
                                        mean, std (C,) the standardisers applied
                                        meta (json) sources and their sha256

Config names (expanded by ``expand``; a stored, expanded list passes through unchanged):

  ndvi            Sentinel-2 L2A NDVI, May-Sep 2023 median composite      1 plane
  aef_pca16       AlphaEarth 2023 annual embedding, PCA to 16 components  16 planes
  <name>_mean3x3  the same plane(s) after a 3x3 box mean (edges 'nearest')

Built once from the exogenous-prior experiment's products, which are read, never changed:

    python -m anchor_ntl.data.exo_layers build --city columbus
"""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from anchor_ntl.config import PROJ, WORKSPACE

EXO_ROOT = PROJ / "data_products" / "exo"
SOURCE = WORKSPACE / "exogenous-prior-senseiver-ntl" / "data"

AEF_PCA16 = tuple(f"aefpc{i:02d}" for i in range(16))
GROUPS = {"ndvi": ("ndvi",), "aef_pca16": AEF_PCA16}
PLANES = ("ndvi",) + AEF_PCA16
SMOOTH = "_mean3x3"


def expand(names) -> list[str]:
    """['p30', 'ndvi', 'aef_pca16_mean3x3'] -> ['p30', 'ndvi', 'aefpc00_mean3x3', ...].
    Names that are not exogenous groups (p30, mean3x3, ...) pass through unchanged."""
    out = []
    for n in names:
        base, suffix = (n[:-len(SMOOTH)], SMOOTH) if n.endswith(SMOOTH) and n[:-len(SMOOTH)] in GROUPS else (n, "")
        out += [p + suffix for p in GROUPS[base]] if base in GROUPS else [n]
    if len(set(out)) != len(out):
        raise ValueError(f"a plane is requested twice in {names}")
    return out


def is_exo(name: str) -> bool:
    return name.removesuffix(SMOOTH) in PLANES


@lru_cache(maxsize=None)
def _layers(city: str) -> dict[str, np.ndarray]:
    path = EXO_ROOT / city / "layers.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: python -m anchor_ntl.data.exo_layers build "
                                f"--city {city}")
    z = np.load(path, allow_pickle=False)
    return {str(n): z["layers"][i].astype(np.float32) for i, n in enumerate(z["channels"])}


def plane(city: str, name: str) -> np.ndarray:
    """One standardised static plane, flat (H*W,)."""
    base = name.removesuffix(SMOOTH)
    r = _layers(city)[base]
    if name.endswith(SMOOTH):
        r = uniform_filter(r, size=3, mode="nearest").astype(np.float32)
    return r.reshape(-1)


# ── build ────────────────────────────────────────────────────────────────────────────
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(city: str = "columbus"):
    """Copy NDVI and AlphaEarth PCA-16 from the exogenous-prior products, standardised with
    that experiment's own standardisers (fit on training-period frames)."""
    if city != "columbus":
        raise ValueError("the daytime layers exist for Columbus only")
    srcs = {"s2": SOURCE / "exo_layers.npz", "aef": SOURCE / "aef_layers.npz"}
    stds = {"ndvi": SOURCE / "exo_feat_std_ndvi.json",
            "aef_pca16": SOURCE / "exo_feat_std_aefpc00-aefpc15_n16.json"}
    raw = {}
    for p in srcs.values():
        z = np.load(p, allow_pickle=False)
        raw.update({str(n): z["layers"][i] for i, n in enumerate(z["channels"])})
    mean, std = {}, {}
    for f in stds.values():
        d = json.loads(f.read_text())
        mean.update(zip(d["channels"], d["mean"]))
        std.update(zip(d["channels"], d["std"]))
    layers = np.stack([(raw[n] - mean[n]) / std[n] for n in PLANES]).astype(np.float32)
    assert np.isfinite(layers).all()
    meta = {"sources": {str(p.relative_to(WORKSPACE)): _sha(p)
                        for p in list(srcs.values()) + list(stds.values())},
            "ndvi": "Sentinel-2 L2A, median composite 2023-05-01..2023-09-30 (before the test year)",
            "aef_pca16": "AlphaEarth annual embedding 2023, mean-aggregated to the VIIRS grid, PCA-16"}
    out = EXO_ROOT / city / "layers.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, layers=layers, channels=np.array(PLANES),
             mean=np.array([mean[n] for n in PLANES], np.float64),
             std=np.array([std[n] for n in PLANES], np.float64), meta=json.dumps(meta))
    print(f"[exo] {out}: {layers.shape}, per-plane sd "
          f"{np.round(layers.reshape(len(PLANES), -1).std(1)[:3], 3)} ...")


def main():
    ap = argparse.ArgumentParser(description="Build the static daytime layers.")
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--city", default="columbus")
    a = ap.parse_args()
    build(a.city)


if __name__ == "__main__":
    main()
