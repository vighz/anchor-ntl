"""anchor_improved/paths.py — every path the project reads or writes, resolved in one place.

Two layouts are supported, and nothing here is host-specific:

* Release (this repository): ``anchor-ntl/ANCHOR_improved``. The framework package
  ``anchor_ntl`` (data store, frozen masks, loss, per-case metric) is the parent folder.
* Original workspace, where the paper's checkpoints were trained:
  ``<workspace>/ANCHOR_improved`` next to ``<workspace>/anchor-ntl``.

This is the only file of the released code whose executable statements differ from the training
code (see ANCHOR_improved/PROVENANCE.json); in the original layout it resolves the same paths.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
PROJ = PKG.parent.parent                          # ANCHOR_improved/
WORKSPACE = PROJ.parent                           # release: anchor-ntl/ ; original: the workspace
# Established framework, used READ-ONLY: the parent folder when ANCHOR_improved/ sits inside the
# anchor-ntl repository (release layout), else the sibling folder anchor-ntl/ (original layout).
ANCHOR_NTL = WORKSPACE if (WORKSPACE / "anchor_ntl").is_dir() else WORKSPACE / "anchor-ntl"
DATA_PRODUCTS = ANCHOR_NTL / "data_products"      # READ-ONLY
FROZEN = ANCHOR_NTL / "frozen"                    # READ-ONLY

CONFIGS = PROJ / "configs"
CACHE = Path(os.environ.get("ANCHOR_IMPROVED_CACHE", PROJ / "cache"))
RUNS = PROJ / "runs"
REPORTS = PROJ / "reports"
MANIFESTS = PROJ / "data_manifests"
LOGS = PROJ / "logs"
PREDICTIONS = PROJ / "predictions"

# Directories this project may write to (asserted by tests/test_no_mutation_existing_repo.py).
WRITABLE_ROOTS = (PROJ,)


def use_anchor_ntl():
    """Make the established framework importable (read-only use of its eval/loss contracts)."""
    p = str(ANCHOR_NTL)
    if p not in sys.path:
        sys.path.insert(0, p)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
