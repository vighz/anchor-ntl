"""tests/test_paper_release.py: the paper release is complete and is what produced the paper.

Seven checks, all CPU-only. 1-4 and 6-7 need only this repository; 5 also needs the data
(docs/DATA.md) and is skipped without it.

  1 manifest     every file in checkpoints/paper/ matches MANIFEST.json (size and SHA-256)
  2 config hash  each checkpoint's config_resolved.yaml hashes to the value stored in run.json
                 and in best.pt
  3 configs      the shipped experiment configs (ANCHOR_improved/configs/experiments/) resolve
                 to the same hash as the checkpoints trained from them
  4 provenance   the released code's docstring-free syntax tree equals the training code's for
                 every file except the two path changes listed in ANCHOR_improved/PROVENANCE.json
                 (skipped under a Python minor version other than the recorded one)
  5 models       every checkpoint builds from its config, loads with strict=True and has
                 33,843 trainable parameters (needs data_products/; the same-input variant also
                 needs ANCHOR_improved/cache/priors/<city>_last30.npy, else skipped)
  6 headline     ANCHOR_improved/scripts/paper_headline.py recomputes the Benchmark A / B rows
                 and paired intervals from the shipped per-case scores and they equal the
                 paper's stored tables (results/paper/tables/)
  7 per-case     the shipped per-case files match their summary JSON (case counts, medians)

    python -m tests.test_paper_release            # all
    python -m tests.test_paper_release --only 1,2,3
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import platform
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
AI = REPO / "ANCHOR_improved"
CKPT = REPO / "checkpoints" / "paper"
sys.path.insert(0, str(AI / "src"))
sys.path.insert(0, str(AI / "tools"))
sys.path.insert(0, str(AI / "scripts"))

N_PARAMS = 33843


def _manifest():
    return json.loads((CKPT / "MANIFEST.json").read_text())["runs"]


def test_manifest():
    runs = _manifest()
    assert len(runs) == 36, len(runs)
    on_disk = sorted(p.name for p in CKPT.iterdir() if p.is_dir())
    assert on_disk == sorted(runs), "checkpoint folders differ from MANIFEST.json"
    for name, rec in runs.items():
        for f, h in rec["files"].items():
            p = CKPT / name / f
            assert p.stat().st_size == h["bytes"], p
            assert hashlib.sha256(p.read_bytes()).hexdigest() == h["sha256"], p
    print(f"1 manifest: 36 checkpoints, {sum(len(r['files']) for r in runs.values())} files match")


def test_config_hash():
    import torch
    from anchor_improved import config as C
    for name, rec in _manifest().items():
        d = C._read(CKPT / name / "config_resolved.yaml")
        h = C.config_hash(d)
        meta = json.loads((CKPT / name / "run.json").read_text())
        ck = torch.load(CKPT / name / "best.pt", map_location="cpu", weights_only=False)
        assert h == rec["config_hash"] == meta["config_hash"] == ck["config_hash"], (name, h)
    print("2 config hash: all 36 equal run.json and best.pt")


def test_configs_resolve():
    from anchor_improved import config as C
    seen = {}
    for name, rec in _manifest().items():
        cfg_path = REPO / rec["config"]
        assert cfg_path.exists(), cfg_path
        h = seen.setdefault(rec["config"], C.config_hash(C.load(cfg_path)))
        assert h == rec["config_hash"], (name, rec["config"], h, rec["config_hash"])
    print(f"3 configs: {len(seen)} shipped experiment configs resolve to their checkpoints' hashes")


def test_provenance():
    from code_fingerprint import code_sha256
    prov = json.loads((AI / "PROVENANCE.json").read_text())
    if platform.python_version_tuple()[:2] != tuple(prov["python"].split(".")[:2]):
        print(f"4 provenance: SKIPPED (Python {platform.python_version()}, fingerprints recorded under {prov['python']})")
        return
    changed = set(prov["functional_changes"])
    n = 0
    for rel, rec in prov["files"].items():
        now = code_sha256(AI / rel)
        assert now == rec["release_code_sha256"], f"{rel} changed since PROVENANCE.json was written"
        if "original_code_sha256" in rec and rel not in changed:
            assert now == rec["original_code_sha256"], f"{rel}: executable code differs from the training code"
            n += 1
    on_disk = {str(p.relative_to(AI)) for p in list((AI / "src").rglob("*.py")) + list((AI / "scripts").glob("*.py"))
               + list((AI / "tools").glob("*.py"))}
    assert on_disk == set(prov["files"]), on_disk ^ set(prov["files"])
    print(f"4 provenance: {n} files compute exactly what the training code computed; "
          f"{len(changed)} path-only changes; {len(prov['release_only'])} release-only tools")


def test_models():
    import torch
    from anchor_improved import config as C, paths
    if not (paths.DATA_PRODUCTS / "fields" / "columbus" / "data.npy").exists():
        print("5 models: SKIPPED (data_products/ not present; see docs/DATA.md)")
        return
    from anchor_improved.training.trainer import build
    done, skipped = 0, []
    for name in _manifest():
        d = C._read(CKPT / name / "config_resolved.yaml")
        cfg = C.to_cfg(d)
        if d["data"].get("prior") == "last30" and not (paths.CACHE / "priors" / f"{d['data']['city']}_last30.npy").exists():
            skipped.append(name)
            continue
        ck = torch.load(CKPT / name / "best.pt", map_location="cpu", weights_only=False)
        _, _, model = build(cfg, ck["feature_stats"])
        model.load_state_dict(ck["model"], strict=True)
        assert model.n_params == N_PARAMS, (name, model.n_params)
        done += 1
    print(f"5 models: {done} checkpoints load strictly with {N_PARAMS:,} parameters"
          + (f"; {len(skipped)} same-input checkpoints skipped (no Last_30 cache)" if skipped else ""))


def test_headline():
    import paper_headline as PH
    tables, sig, _ = PH.compute()
    bad = PH.check(tables, sig)
    assert bad == 0, f"{bad} numbers differ from the paper's tables"
    a = tables["track_A"]["ANCHOR"]
    print(f"6 headline: Benchmark A/B rows and paired intervals equal the paper's tables "
          f"(ANCHOR track A median R2 {a['R2']:.4f} ± {a['R2_sd']:.4f})")


def test_per_case():
    import numpy as np
    import pandas as pd
    n = 0
    for run in sorted((REPO / "results" / "paper" / "columbus").glob("*_full")):
        for split, cases in (("test", 8550), ("trackb", 2835)):
            df = pd.read_csv(run / f"metrics_{split}.csv")
            js = json.loads((run / f"metrics_{split}.json").read_text())
            assert len(df) == cases == js["n_cases"], (run.name, split, len(df))
            assert abs(np.nanmedian(df["R2_COD"]) - js["median"]["R2_COD"]) < 1e-6, (run.name, split)
            n += 1
    print(f"7 per-case: {n} shipped per-case files agree with their summaries")


TESTS = {1: test_manifest, 2: test_config_hash, 3: test_configs_resolve, 4: test_provenance,
         5: test_models, 6: test_headline, 7: test_per_case}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(map(str, TESTS)))
    a = ap.parse_args()
    for k in map(int, a.only.split(",")):
        TESTS[k]()
    print("all requested checks passed")
