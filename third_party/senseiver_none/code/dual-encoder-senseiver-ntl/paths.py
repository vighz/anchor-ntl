"""dual-encoder-senseiver-ntl/paths.py

Single import that wires the REUSED machinery onto ``sys.path``. Nothing in this project
re-implements the loader, the prior bank, the cloud mask, the metrics or the eval harness —
they are imported from ``conditional-senseiver-ntl/`` and ``columbus_ntl/`` exactly as the
decoder-prior ablations did, so every number stays apples-to-apples with the shipped
QC-Senseiver results.

``REU-2025-Orry-main/`` stays READ-ONLY (imported for CMViT only, never written).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                  # senseiver_knn_starter/
COND = ROOT / "conditional-senseiver-ntl"
DPA = COND / "decoder_prior_ablations"
CNTL = ROOT / "columbus_ntl"

for _p in (ROOT, ROOT / "senseiver", ROOT / "knn", CNTL, COND, DPA, DPA / "models",
           HERE, HERE / "models"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def git_sha(short=True):
    """Current git SHA (logged with every run, per the research-hygiene invariant)."""
    try:
        cmd = ["git", "-C", str(ROOT), "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
        return subprocess.check_output(cmd, text=True).strip()
    except Exception:
        return "unknown"


def dirty():
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return None
