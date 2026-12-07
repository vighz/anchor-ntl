"""anchor_improved/geo/static_store.py — merge built static channels into one per-city cache.

cache/features/static_<city>.npz holds names (C,) + stack (C, H, W) float32; a sidecar JSON
records which builder produced each channel. Builders may run concurrently: writes are
serialised with an fcntl lock and replace the file atomically.
"""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def merge_static(city: str, channels: dict, source: str):
    d = ROOT / "cache" / "features"
    d.mkdir(parents=True, exist_ok=True)
    dst, meta = d / f"static_{city}.npz", d / f"static_{city}.json"
    with open(d / f".static_{city}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur, src = {}, {}
        if dst.exists():
            z = np.load(dst)
            cur = {str(n): z["stack"][i] for i, n in enumerate(z["names"])}
            src = json.loads(meta.read_text()) if meta.exists() else {}
        for k, v in channels.items():
            cur[k] = np.asarray(v, np.float32)
            src[k] = source
        names = sorted(cur)
        tmp = d / f"static_{city}.tmp.npz"
        np.savez_compressed(tmp, names=np.array(names), stack=np.stack([cur[n] for n in names]))
        tmp.rename(dst)
        meta.write_text(json.dumps(src, indent=2))
