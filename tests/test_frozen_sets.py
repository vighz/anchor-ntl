"""Invariants of the frozen mask bank / evaluation sets. Reads masks only — no radiance, no
predictions, so running it never 'evaluates' anything on the test set.
test_evalsets also reads the strict-clear flags in data_products/qf_<city>.npz (docs/DATA.md) and
is skipped, with the reason, without them; the other two need only frozen/.

    python -m tests.test_frozen_sets
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys

import numpy as np

from anchor_ntl.config import FROZEN, PROJ
from anchor_ntl.masks import bank as B

HW = B.H * B.W


def test_manifest_hashes():
    man = json.loads((FROZEN / "MANIFEST.json").read_text())
    for rel, h in man["sha256"].items():
        assert hashlib.sha256((FROZEN / rel).read_bytes()).hexdigest() == h, rel
    return len(man["sha256"])


def _skip(reason: str) -> None:
    """Skip the calling test: pytest.skip under pytest, a printed SKIPPED line under python -m."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"SKIPPED: {reason}")


def test_evalsets():
    missing = [c for c in B.CITIES if not (PROJ / "data_products" / f"qf_{c}.npz").is_file()]
    if missing:
        return _skip("test_evalsets needs data_products/qf_<city>.npz (docs/DATA.md); missing for "
                     + ", ".join(missing))
    _, strict_cache = None, {c: B.load_strict(c) for c in B.CITIES}
    stats = {}
    for split in ("val", "test"):
        for c in B.CITIES:
            rows = list(csv.DictReader(open(FROZEN / f"evalset_{split}_{c}.csv")))
            z = np.load(FROZEN / f"evalset_{split}_{c}.npz")
            obs = np.unpackbits(z["observed_packed"], axis=1)[:, :HW].astype(bool)
            ev = np.unpackbits(z["eval_packed"], axis=1)[:, :HW].astype(bool)
            dates, strict = strict_cache[c]
            pos = {d: i for i, d in enumerate(dates)}
            lo, hi = B.windows(c)[split]
            assert len(rows) == len(obs) == len(ev)
            for r, o, e in zip(rows, obs, ev):
                a = strict[pos[r["anchor_date"]]]
                assert lo <= r["anchor_date"] <= hi and r["anchor_date"] not in B.EXCLUDE
                assert a.mean() >= B.ANCHOR_MIN_VALID
                assert not (o & e).any(), "observed and eval pixels overlap"
                assert not (o & ~a).any() and not (e & ~a).any(), "pixel outside anchor strict-clear"
                assert (o | e).sum() == a.sum(), "observed + eval must partition anchor clear px"
                assert e.sum() >= B.MIN_EVAL_PX and o.sum() > 0
                if r["kind"].startswith("real"):
                    assert r["source_date"] != r["anchor_date"] or r["source_city"] != c
                    assert B.split_of(r["source_city"], r["source_date"]) == split, \
                        "source mask from another split"
                    m = float(r["realized_missing"])
                    assert B.MISS_LO <= m <= B.MISS_HI, (r, m)
                    if r["kind"] == "real_curve" and "*nearest" not in r["target_bin"]:
                        b0, b1 = map(float, r["target_bin"].strip("[)").split(","))
                        assert b0 - 1e-9 <= m <= b1 + 1e-9
                    # the transplanted mask really is that source date's not-strict footprint
                    sd, sc = r["source_date"], r["source_city"]
                    sdates, sstrict = strict_cache[sc]
                    M = ~sstrict[sdates.index(sd)]
                    assert np.array_equal(o, a & ~M) and np.array_equal(e, a & M)
                else:
                    tgt = float(r["target_bin"].split("=")[1])
                    assert float(r["realized_missing"]) >= tgt - 1e-6
            kinds = {}
            for r in rows:
                kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
            stats[f"{split}/{c}"] = kinds
    return stats


def test_split_disjoint_sources():
    rows = list(csv.DictReader(open(FROZEN / "mask_bank" / "mask_bank_index.csv")))
    for r in rows:
        if r["in_pool"] == "1":
            assert B.split_of(r["city"], r["source_date"]) == r["split"]
    return len(rows)


if __name__ == "__main__":
    print("manifest files verified:", test_manifest_hashes())
    print("bank rows:", test_split_disjoint_sources())
    for k, v in (test_evalsets() or {}).items():
        print(k, v)
    print("FROZEN-SET TESTS PASS")
