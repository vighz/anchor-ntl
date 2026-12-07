"""anchor_ntl/config.py — single source of names, paths and global settings.

MODEL_NAME is defined ONCE here; every config, table and figure reads it, so a rename is a
one-line change. Paths to the read-only sibling projects and the shared NTL data are
resolved here and nowhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

MODEL_NAME = "ANCHOR"

PKG = Path(__file__).resolve().parent
PROJ = PKG.parent                                   # anchor-ntl/
WORKSPACE = PROJ.parent                             # senseiver_knn_starter/

# READ-ONLY siblings: imported, never written (asserted by tests/test_readonly.py)
READONLY = {
    "conditional": WORKSPACE / "conditional-senseiver-ntl",
    "temporal": WORKSPACE / "conditional-senseiver-ntl" / "temporal-senseiver",
    "exogenous": WORKSPACE / "exogenous-prior-senseiver-ntl",
    "dual_encoder": WORKSPACE / "dual-encoder-senseiver-ntl",
    "orry": WORKSPACE / "REU-2025-Orry-main",
    "columbus_ntl": WORKSPACE / "columbus_ntl",
}

RUNS = PROJ / "runs"
RESULTS = PROJ / "results"
FROZEN = PROJ / "frozen"
LOGS = PROJ / "logs"


def load_global(path: Path | None = None) -> dict:
    return yaml.safe_load((path or PROJ / "configs" / "global.yaml").read_text())


def gpu_guard(cfg: dict | None = None):
    """Pin CUDA_VISIBLE_DEVICES to the configured GPU and cap this process's memory share.
    Must be called before the first CUDA allocation."""
    cfg = cfg or load_global()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(g) for g in cfg["gpu_ids"]))
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(cfg["gpu_mem_fraction"]), 0)
        free, total = torch.cuda.mem_get_info(0)
        need = float(cfg["gpu_mem_fraction"]) * total
        if free < need:
            raise RuntimeError(f"GPU guard: {free/2**30:.1f} GiB free < {need/2**30:.1f} GiB "
                               "requested; another user holds the GPU — back off")
    return cfg
