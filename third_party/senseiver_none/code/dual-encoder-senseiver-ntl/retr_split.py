"""dual-encoder-senseiver-ntl/retr_split.py

**The validation split** — the one thing the frozen dual-encoder line never had.

RESULTS.md caveat 5: *"Checkpoint selection is ``last.ckpt`` on train loss — there is no
validation split."* The latent sweep then showed exactly why that matters: extra capacity
was absorbed into a train-fit bias offset (train loss fell monotonically with latent size
while held-out R2 did not move), and train loss cannot tell that apart from real learning.
Every run in the retrieval line therefore checkpoints on **held-out R2**.

DEFINITION (fixed, never re-derived per run):

    train  =  paper_year train frames with year <= 2022     (1,985 frames)
    val    =  paper_year train frames with year == 2023     (  184 frames)
    test   =  paper_year test frames,  year == 2024         (  176 frames)   UNCHANGED

Why calendar year 2023, and not a random or strided subset:

1. **It is carved out of the training years only.** Every val frame is a <= 2023 date that
   the frozen protocol already called "train". The 2024 test set is never touched, so the
   test protocol of RESULTS.md (seed-33 masks, 176 x 30 = 5,280 instances) is bit-identical
   to the frozen one.
2. **It mirrors the train -> test structure.** The frozen protocol trains on the past and
   tests on the following year; this validates on the past-most year and tests on the next.
   Model selection therefore rehearses the deployment gap instead of an easier one.
3. **A strided / random subset would leak.** Nightlight frames days apart are near-copies,
   so a val frame sandwiched between train frames is largely memorisable from its
   neighbours. A contiguous year is the weakest such coupling available (only the two
   frames at the seam are temporally adjacent to train).
4. **Full seasonal coverage.** 184 frames spanning Jan -> Dec, so val R2 is not a
   summer-only or winter-only statistic. 8.5% of the training frames is a cheap price.

STANDARDISER HYGIENE. ``cond_standardizer_strict.json`` / ``prior_feat_std_strict.json``
were fit on 12 randomly drawn frames of the *full* 2012-2023 train pool. Verified
(``scripts/retr_val_audit.py``): **none of the 12 falls in 2023**, so the cached statistics
carry zero information from the validation year and are reused unchanged — which also keeps
``sigma_anom`` identical to every frozen run, so checkpoints stay mutually comparable and
the eval-time ``sigma_anom`` assertion still holds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths                                              # noqa: F401,E402  sys.path wiring
import columbus_data                                      # noqa: E402

VAL_YEAR = 2023                     # the held-out training year
TEST_YEAR = 2024                    # untouched; the frozen RESULTS.md protocol


def split_train_val(train_idx, year):
    """(train, val) frame-index arrays from a paper_year train pool. Pure function of the
    frame years — no RNG, no run seed, identical in every run and every script."""
    year = np.asarray(year)
    train_idx = np.asarray(train_idx)
    yv = year[train_idx]
    if not np.all(yv <= VAL_YEAR):
        raise ValueError(f"train pool contains a year > {VAL_YEAR}; wrong split_mode?")
    val = train_idx[yv == VAL_YEAR]
    tr = train_idx[yv < VAL_YEAR]
    if val.size == 0:
        raise ValueError(f"no {VAL_YEAR} frames in the train pool")
    return tr, val


def describe(train_idx, val_idx, test_idx=None):
    d = columbus_data.frame_dates()
    parts = [f"train {train_idx.size} ({d[train_idx[0]]}..{d[train_idx[-1]]})",
             f"val {val_idx.size} ({d[val_idx[0]]}..{d[val_idx[-1]]})"]
    if test_idx is not None and len(test_idx):
        parts.append(f"test {len(test_idx)} ({d[test_idx[0]]}..{d[test_idx[-1]]})")
    return "  |  ".join(parts)
