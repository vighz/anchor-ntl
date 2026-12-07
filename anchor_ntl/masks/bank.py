"""anchor_ntl/masks/bank.py — Phase 1: real cloud-mask bank (RMB) + frozen evaluation sets.

Clear definition ("strict clear", from the C1 HDF5 QF layers, see DATA_INVENTORY.md):
    QF_Cloud_Mask confidence == confident clear AND cirrus bit == 0 AND
    Mandatory_Quality_Flag in {0, 1} (C1 high quality) AND radiance not fill.
A source mask is the NOT-strict-clear footprint of a real date. Source masks are split by
SOURCE year: train <= 2022, val = 2023, test = 2024-01-01..2025-01-31. An anchor (the date
being reconstructed) only ever receives masks from its own split, never its own date.

Per anchor date (strict-clear fraction >= ANCHOR_MIN_VALID) the frozen set holds:
  real_curve    10 same-city masks, one per 5-pt missingness bin, bins rotated across
                anchors so the 17 bins 10-95 % are covered evenly
  real_natural  10 same-city masks drawn uniformly from the split's source pool (the city's
                empirical cloud-fraction distribution, truncated to realised 10-95 %)
  real_xcity     5 masks drawn uniformly from the OTHER cities' same-split pools (robustness)
  synth_noise    5 CMViT-style smoothed-noise 2x2-patch masks (11x11 box filter), target
                missingness = realised missingness of real_natural masks 0-4
  synth_box      5 random-rectangle masks, same targets
observed = anchor strict-clear AND NOT mask; eval = anchor strict-clear AND mask.
"Missingness" = 1 - |observed| / (H*W) (native gaps + transplanted mask).

    python -m anchor_ntl.masks.bank
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import date

import numpy as np
from scipy.ndimage import uniform_filter

from anchor_ntl.config import FROZEN, PROJ, RESULTS

CITIES = ["columbus", "phoenix", "dfw", "cairo", "paris", "xian"]
# Per-city windows (2026-10-14): anchor_ntl/splits.py. Kept here only as the split NAMES.
SPLITS_LEGACY_UNUSED = {"train": ("2012-01-01", "2022-12-31"), "val": ("2023-01-01", "2023-12-31"),
          "test": ("2024-01-01", "2025-01-31")}
EXCLUDE = {"2024-07-24"}                       # Suomi NPP anomaly
ANCHOR_MIN_VALID = 0.90
SOURCE_MIN_VISIBLE = 0.05                      # a source mask must leave >= 5 % of its own grid clear
MISS_LO, MISS_HI, BIN = 0.10, 0.95, 0.05
BINS = [(round(MISS_LO + i * BIN, 2), round(MISS_LO + (i + 1) * BIN, 2))
        for i in range(int(round((MISS_HI - MISS_LO) / BIN)))]          # 17 bins
N_CURVE, N_NATURAL, N_XCITY, N_SYNTH_NOISE, N_SYNTH_BOX = 10, 10, 5, 5, 5
MIN_EVAL_PX = 200
BASE_SEED = 20261012
H = W = 224


def load_strict(city):
    q = np.load(PROJ / "data_products" / f"qf_{city}.npz")
    dates = [str(d) for d in q["dates"]]
    strict = np.unpackbits(q["strict"], axis=1)[:, :H * W].astype(bool)
    return dates, strict


from anchor_ntl.splits import split_of as _split_of, windows  # noqa: E402

SPLITS = ("train", "val", "test")


def split_of(city, d):
    return _split_of(city, d)


def _legacy_split_of(d):
    for s, (lo, hi) in SPLITS_LEGACY_UNUSED.items():
        if lo <= d <= hi:
            return s
    return None


def rng_for(*keys):
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, *keys]))


# ── synthetic masks ─────────────────────────────────────────────────────────────────
def synth_noise(anchor_valid, target, rng, p=2, k=11):
    """CMViT-style: uniform noise on the patch grid, k x k box filter (reflect), patches with
    the highest smoothed score are masked until realised missingness >= target."""
    nh, nw = H // p, W // p
    score = uniform_filter(rng.random((nh, nw)), size=k, mode="reflect").ravel()
    order = np.argsort(-score)
    m = np.zeros((nh, nw), bool)
    valid_p = anchor_valid.reshape(nh, p, nw, p).sum(axis=(1, 3)).ravel()
    n_valid = anchor_valid.sum()
    need = n_valid - (1 - target) * H * W                      # valid px to hide
    cum = np.cumsum(valid_p[order])
    n_take = int(np.searchsorted(cum, need) + 1) if need > 0 else 0
    m.ravel()[order[:n_take]] = True
    return np.repeat(np.repeat(m, p, 0), p, 1).ravel()


def synth_box(anchor_valid, target, rng, lo=8, hi=64):
    m = np.zeros((H, W), bool)
    n_valid = anchor_valid.sum()
    for _ in range(10000):
        if (anchor_valid & ~m.ravel()).sum() <= (1 - target) * H * W:
            break
        h, w = rng.integers(lo, hi + 1, 2)
        r, c = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        m[r:r + h, c:c + w] = True
    return m.ravel()


# ── builder ─────────────────────────────────────────────────────────────────────────
def build():
    FROZEN.mkdir(parents=True, exist_ok=True)
    (FROZEN / "mask_bank").mkdir(exist_ok=True)
    data = {c: load_strict(c) for c in CITIES}

    # 1) bank: every source mask with its split, by SOURCE year
    bank_rows, pools = [], {}
    for ci, c in enumerate(CITIES):
        dates, strict = data[c]
        keep = []
        for i, d in enumerate(dates):
            s = split_of(c, d)
            vis = strict[i].mean()
            ok = s is not None and d not in EXCLUDE and vis >= SOURCE_MIN_VISIBLE
            bank_rows.append(dict(city=c, source_date=d, split=s or "out_of_window",
                                  cloud_fraction=round(1 - float(vis), 6),
                                  in_pool=int(ok)))
            if ok:
                keep.append(i)
        idx = np.array(keep)
        np.savez_compressed(FROZEN / "mask_bank" / f"{c}_source_masks.npz",
                            source_dates=np.array([dates[i] for i in idx]),
                            split=np.array([split_of(c, dates[i]) for i in idx]),
                            missing_packed=np.packbits(~strict[idx], axis=1),
                            shape=np.array([H, W]))
        for s in SPLITS:
            sel = [i for i in idx if split_of(c, dates[i]) == s]
            pools[(c, s)] = (sel, ~strict[sel])
    with open(FROZEN / "mask_bank" / "mask_bank_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(bank_rows[0])); w.writeheader(); w.writerows(bank_rows)

    # 2) frozen evaluation sets (val + test). Train masks are drawn on the fly from the
    #    train pool by each learned method's loader (Phase 4), never from val/test.
    recon = json.loads((RESULTS / "cmvit_split_reconstruction.json").read_text())
    first_test = {c: r["variants"]["patch<=75 & x2 complete"]["implied_first_test_date"]
                  for c, r in recon.items()}
    summary = {}
    for si, split in enumerate(["val", "test"]):
        for ci, c in enumerate(CITIES):
            dates, strict = data[c]
            anchors = [i for i, d in enumerate(dates) if split_of(c, d) == split
                       and d not in EXCLUDE and strict[i].mean() >= ANCHOR_MIN_VALID]
            src_idx, src_masks = pools[(c, split)]
            x_idx = [(oc, j) for oc in CITIES if oc != c for j in range(len(pools[(oc, split)][0]))]
            rows, obs_l, ev_l = [], [], []
            for a_k, a in enumerate(anchors):
                rng = rng_for(si, ci, a_k)
                av = strict[a]
                ad = dates[a]
                own = np.array([j for j, s in enumerate(src_idx) if s != a])
                obs_all = av[None] & ~src_masks[own]
                miss_all = 1 - obs_all.sum(1) / (H * W)
                n_eval_all = (av[None] & src_masks[own]).sum(1)
                ok_all = (miss_all >= MISS_LO) & (miss_all <= MISS_HI) & (n_eval_all >= MIN_EVAL_PX)

                def add(kind, k, M, src_city, src_date, target_bin=""):
                    obs = av & ~M
                    ev = av & M
                    rows.append(dict(city=c, split=split, anchor_date=ad, kind=kind, k=k,
                                     source_city=src_city, source_date=src_date,
                                     target_bin=target_bin,
                                     realized_missing=round(1 - obs.sum() / (H * W), 6),
                                     n_observed=int(obs.sum()), n_eval=int(ev.sum()),
                                     anchor_valid=round(float(av.mean()), 6),
                                     cmvit_zeroshot_clean=int(c != "columbus"
                                                              or ad >= first_test["columbus"]),
                                     cmvit_finetune_clean=(int(ad >= first_test[c])
                                                           if c in ("phoenix", "paris", "xian")
                                                           else "")))
                    obs_l.append(np.packbits(obs)); ev_l.append(np.packbits(ev))

                # real_curve
                for j in range(N_CURVE):
                    lo, hi = BINS[(a_k * N_CURVE + j) % len(BINS)]
                    cand = np.where(ok_all & (miss_all >= lo) & (miss_all < hi + (hi == MISS_HI) * 1e-9))[0]
                    note = f"[{lo:.2f},{hi:.2f})"
                    if len(cand) == 0:                     # nearest available, recorded as such
                        cand = np.where(ok_all)[0]
                        mid = (lo + hi) / 2
                        cand = cand[np.argsort(np.abs(miss_all[cand] - mid))[:1]]
                        note += "*nearest"
                    pick = own[rng.choice(cand)]
                    add("real_curve", j, src_masks[pick], c, dates[src_idx[pick]], note)
                # real_natural
                nat = rng.choice(np.where(ok_all)[0], N_NATURAL, replace=False)
                nat_miss = []
                for j, p in enumerate(nat):
                    add("real_natural", j, src_masks[own[p]], c, dates[src_idx[own[p]]])
                    nat_miss.append(float(miss_all[p]))
                # real_xcity
                got = 0
                for t in rng.permutation(len(x_idx)):
                    oc, j = x_idx[t]
                    M = pools[(oc, split)][1][j]
                    obs = av & ~M
                    m = 1 - obs.sum() / (H * W)
                    if MISS_LO <= m <= MISS_HI and (av & M).sum() >= MIN_EVAL_PX:
                        add("real_xcity", got, M, oc, data[oc][0][pools[(oc, split)][0][j]])
                        got += 1
                        if got == N_XCITY:
                            break
                # synthetic, matched to real_natural 0..4
                for j in range(N_SYNTH_NOISE):
                    add("synth_noise", j, synth_noise(av, nat_miss[j], rng), "synthetic", "",
                        f"target={nat_miss[j]:.6f}")
                for j in range(N_SYNTH_BOX):
                    add("synth_box", j, synth_box(av, nat_miss[j], rng), "synthetic", "",
                        f"target={nat_miss[j]:.6f}")

            stem = FROZEN / f"evalset_{split}_{c}"
            np.savez_compressed(f"{stem}.npz", observed_packed=np.stack(obs_l),
                                eval_packed=np.stack(ev_l), shape=np.array([H, W]))
            with open(f"{stem}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
            summary[f"{split}/{c}"] = dict(
                n_anchor_dates=len(anchors), n_instances=len(rows),
                first_anchor=dates[anchors[0]], last_anchor=dates[anchors[-1]],
                n_source_masks=len(src_idx),
                curve_nearest_fallbacks=sum("*nearest" in r["target_bin"] for r in rows),
                median_n_eval=int(np.median([r["n_eval"] for r in rows])))
            print(split, c, summary[f"{split}/{c}"], flush=True)

    # 3) hashes
    man = {}
    for p in sorted(FROZEN.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            man[str(p.relative_to(FROZEN))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (FROZEN / "MANIFEST.json").write_text(json.dumps(dict(
        built=date.today().isoformat(), base_seed=BASE_SEED, anchor_min_valid=ANCHOR_MIN_VALID,
        source_min_visible=SOURCE_MIN_VISIBLE, missingness_range=[MISS_LO, MISS_HI],
        bins=BINS, per_anchor=dict(real_curve=N_CURVE, real_natural=N_NATURAL,
                                   real_xcity=N_XCITY, synth_noise=N_SYNTH_NOISE,
                                   synth_box=N_SYNTH_BOX), min_eval_px=MIN_EVAL_PX,
        exclude=sorted(EXCLUDE), splits={c: windows(c) for c in CITIES}, summary=summary, sha256=man), indent=2))


if __name__ == "__main__":
    build()
