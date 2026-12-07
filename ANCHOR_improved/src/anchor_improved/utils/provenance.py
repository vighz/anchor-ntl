"""anchor_improved/utils/provenance.py — code version, data fingerprints, environment."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from anchor_improved.paths import DATA_PRODUCTS, FROZEN, PROJ, WORKSPACE


def sha256(path, n=None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if n:
            h.update(f.read(n))
        else:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def code_version() -> dict:
    """git commit + dirty flag of the workspace, or the .code_version written by the OSC sync."""
    cv = PROJ / ".code_version"
    try:
        sha = subprocess.run(["git", "-C", str(WORKSPACE), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(WORKSPACE), "status", "--porcelain", "--", "ANCHOR_improved"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        if sha:
            return {"git_commit": sha, "dirty_tree": bool(dirty), "src_hash": src_hash()}
    except Exception:
        pass
    if cv.exists():
        return json.loads(cv.read_text())
    return {"git_commit": None, "dirty_tree": None, "src_hash": src_hash()}


def src_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((PROJ / "src").rglob("*.py")) + sorted((PROJ / "scripts").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def data_fingerprints(city="columbus") -> dict:
    fd = DATA_PRODUCTS / "fields" / city
    return {"split_idx": sha256(fd / "split_idx.json"),
            "frame_dates": sha256(fd / "frame_dates.txt"),
            "test_masks": sha256(FROZEN / "track_a" / f"masks_test_{city}.npz"),
            "data_head": sha256(fd / "data.npy", 1 << 24),
            "mask_head": sha256(fd / "mask.npy", 1 << 24),
            "prior_info": sha256(DATA_PRODUCTS / "priors" / f"{city}__columbus" / "info.json")}


def environment() -> dict:
    import torch
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
           "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "slurm_cluster": os.environ.get("SLURM_CLUSTER_NAME"),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        env["nvidia_smi"] = None
    return env
