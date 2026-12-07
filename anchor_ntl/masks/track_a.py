"""anchor_ntl/masks/track_a.py — TRACK A: the CMViT paper's own protocol, extended to all six
cities (the `cmvit_pub` protocol of fusion-prior-ablation-ntl, which covered Columbus only).

  usable scene = <= 75 % NaN 2x2 patches AND the shipped Last_30_Clear_Average is complete
                 (manuscript p.14/p.16; reproduces the published train+test totals exactly)
  splits       = anchor_ntl/splits.py windows (test = after the CMViT cut-off; ours shifted
                 back one year); usable scenes only
  masks        = CMViT's generator (conditional-senseiver-ntl/cmvit_mask.cmvit_is_sensor,
                 op-for-op `simulated_cloud_masking`), 75 % of ALL patches, seeds 33..82
  truth        = finite radiance inside masked patches (the paper's definition; NOT strict)
  headline     = R2_COD (eq. 14); NRMSE_mu with the paper's city mean (Columbus 7.00675 =
                 CMViT global_mean; DFW/Paris/Phoenix/Xi'an = their fine-tune ckpt global_mean;
                 Cairo = p.16 rule over its train window, computed here)

The generated patch masks are stored (packed, 112 x 112 per instance) so scoring never depends
on the machine. For Columbus the date lists and masks must equal fusion-prior-ablation-ntl's
`data/cmvit_split.json` + `fp_scoring.bank()` exactly (asserted).

    python -m anchor_ntl.masks.track_a
"""
from __future__ import annotations

import hashlib
import json
import sys

import numpy as np

from anchor_ntl.config import FROZEN, READONLY, RESULTS, WORKSPACE
from anchor_ntl.data.cmvit_split_recon import scan
from anchor_ntl.masks.bank import CITIES
from anchor_ntl.splits import EXCLUDE, split_of, windows

sys.dont_write_bytecode = True
sys.path.insert(0, str(READONLY["conditional"]))
from cmvit_mask import cmvit_is_sensor, _nan_patch_from_avail, cmvit_masked_patch  # noqa: E402

N_MASKS, SEED0, RATIO, H, W, P = 50, 33, 0.75, 224, 224, 2
PAPER_MU = {"columbus": 7.006749153137207, "dfw": 24.203812, "paris": 14.213233,
            "phoenix": 13.362702, "xian": 6.726979}           # CMViT ckpt args (p.16 rule)


def finite_mask(city, date):
    import rasterio
    from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT
    f = (f"{NTL_ROOT}/{CITY_DIRS[city]}/{date[:4]}/DNB_BRDF-Corrected_NTL/"
         f"VNP46A2_DNB_BRDF-Corrected_NTL_qflag_t{date.replace('-', '_')}.tif")
    with rasterio.open(f) as r:
        a = r.read(1)
    return np.isfinite(a), a


def cairo_mu(rows):
    """p.16/p.19 rule: mean radiance over training scenes with < 80 % missing pixels."""
    lo, hi = windows("cairo")["train"]
    vals = []
    for r in rows:
        if lo <= r["date"] <= hi and r["pct_missing"] < 80:
            m, a = finite_mask("cairo", r["date"])
            vals.append(a[m].astype(np.float64))
    v = np.concatenate(vals)
    return float(v.mean()), len(vals)


def build():
    import torch
    torch.set_num_threads(1)
    out_dir = FROZEN / "track_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, mu = {}, dict(PAPER_MU)
    for c in CITIES:
        rows = scan(c)
        usable = [r["date"] for r in rows if r["pct_masked_patches"] <= 75 and r["x2_complete"]
                  and r["date"] not in EXCLUDE]
        sp = {s: [d for d in usable if split_of(c, d) == s] for s in ("train", "val", "test")}
        if c == "cairo":
            mu["cairo"], n_mu = cairo_mu(rows)
            summary["cairo_mu_scenes"] = n_mu
        packed, keys = [], []
        for d in sp["test"]:
            fin, _ = finite_mask(c, d)
            avail = np.where(fin.reshape(-1))[0]
            nanp = _nan_patch_from_avail(avail, H, W, P)
            for k in range(N_MASKS):
                mp = cmvit_masked_patch(nanp, RATIO, SEED0 + k, 11)
                packed.append(np.packbits(mp.reshape(-1)))
                keys.append((d, k, SEED0 + k))
        np.savez_compressed(out_dir / f"masks_test_{c}.npz", masked_patch_packed=np.stack(packed),
                            date=np.array([k[0] for k in keys]), iter=np.array([k[1] for k in keys]),
                            seed=np.array([k[2] for k in keys]), patch_grid=np.array([112, 112]))
        (out_dir / f"split_{c}.json").write_text(json.dumps(
            dict(rule="nan 2x2 patch fraction <= 0.75 AND shipped Last_30_Clear_Average all finite",
                 windows=windows(c), **{s: v for s, v in sp.items()}), indent=1))
        summary[c] = {s: dict(n=len(v), first=v[0] if v else None, last=v[-1] if v else None)
                      for s, v in sp.items()}
        summary[c]["n_test_instances"] = len(keys)
        print(c, summary[c], flush=True)

    # Columbus must equal the cmvit_pub protocol exactly
    ref = json.loads((WORKSPACE / "fusion-prior-ablation-ntl" / "data" / "cmvit_split.json").read_text())
    mine = json.loads((out_dir / "split_columbus.json").read_text())
    assert mine["test"] == ref["test"]["dates"], "Columbus test dates differ from cmvit_pub"
    assert len(mine["train"]) == ref["train"]["n"] and len(mine["val"]) == ref["val"]["n"], \
        (len(mine["train"]), ref["train"]["n"], len(mine["val"]), ref["val"]["n"])
    assert (mine["train"][0], mine["train"][-1]) == (ref["train"]["first"], ref["train"]["last"])
    assert (mine["val"][0], mine["val"][-1]) == (ref["val"]["first"], ref["val"]["last"])
    # masks: spot-check against the generator exactly as fp_scoring calls it
    z = np.load(out_dir / "masks_test_columbus.npz")
    for j in [0, 49, 4000, len(z["date"]) - 1]:
        d, seed = str(z["date"][j]), int(z["seed"][j])
        fin, _ = finite_mask("columbus", d)
        avail = np.where(fin.reshape(-1))[0]
        is_s = cmvit_is_sensor(avail, H, W, RATIO, seed)
        mp = np.unpackbits(z["masked_patch_packed"][j])[:112 * 112].reshape(112, 112).astype(bool)
        mpix = np.repeat(np.repeat(mp, 2, 0), 2, 1).reshape(-1)
        assert np.array_equal(~mpix[avail], is_s), f"mask mismatch at {d} seed {seed}"
    summary["columbus_matches_cmvit_pub"] = True
    summary["paper_city_mu"] = mu
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out_dir.iterdir())
           if p.name != "MANIFEST.json"}
    (out_dir / "MANIFEST.json").write_text(json.dumps(dict(
        n_masks=N_MASKS, seeds=[SEED0, SEED0 + N_MASKS - 1], mask_ratio=RATIO,
        generator="conditional-senseiver-ntl/cmvit_mask.py:cmvit_masked_patch (k=11, patch=2)",
        truth="finite radiance in masked patches", summary=summary, sha256=man), indent=2))
    print("TRACK A FROZEN; Columbus == cmvit_pub", json.dumps(mu), flush=True)


if __name__ == "__main__":
    build()
