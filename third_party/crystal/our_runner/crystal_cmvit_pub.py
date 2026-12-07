"""fusion-prior-ablation-ntl/crystal_cmvit_pub.py

**CRYSTAL** (REU-2025-Orry-main/CRYSTAL_Code/crystal.py, UNMODIFIED; parameters from
apply_crystal.py: input_imgs_n=5, similar_pix_num_min=7, max_windowsize=0.3, class map with
ts_cluster=3 / NTL_cluster=4) on the cmvit_pub test bank: CMViT's 171 test scenes x 50 masks.

Two variants, identical except for which nights CRYSTAL may use:

  published  the authors' setup: a calendar-year stack around the target night, so the 5
             reference images are the nearest high-quality nights BEFORE OR AFTER it, and the
             class map is built from that whole year. Uses future nights.
  pastonly   equal information to CMViT and our model: the stack is the 365 days ENDING at the
             target night (references can only be earlier nights), and the class map comes from
             2023-03-12 .. 2024-03-11, the year before the first test night.

Per (scene, mask): the base daily mask is the quality flag (0 = high quality) plus CRYSTAL's own
outlier and >80 %-cloudy filters; the withheld pixels are marked 3 (to estimate) and their
radiance is set to NaN, so their true values are never visible to CRYSTAL. CRYSTAL leaves pixels
it cannot match unfilled, so it is scored on the pixels it fills (`coverage` = filled / withheld),
with no fallback. The filled-pixel mask is saved bit-packed so other methods can be re-scored on
exactly CRYSTAL's pixels (score_shared.py).

    python crystal_cmvit_pub.py --variant pastonly --shard 0 --nshards 4 --workers 40 [--limit 40]
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "dual-encoder-senseiver-ntl", ROOT / "REU-2025-Orry-main" / "CRYSTAL_Code",
           HERE / "third_party"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT = HERE / "results" / "crystal"
COLS = ["frame_idx", "date", "iter", "seed", "n_query", "coverage", "N", "R2_COD", "R2",
        "NRMSE_mu", "NRMSE", "RMSE", "MAE", "Bias"]
PAST_DAYS = 365

_S = {}                                           # fork-shared stack + bank (set in main)


def _init():
    import crystal
    crystal.tqdm = lambda x=None, *a, **k: (x if x is not None else [])   # silence per-pixel bar


def _window(t, variant):
    """(band indices into the stack, band_target, class map) for the target frame t."""
    d, pos = _S["dates"], _S["pos"][t]
    if variant == "published":
        yr = d[pos][:4]
        bands = np.where(np.char.startswith(d, yr))[0]
        cmap = _S["class_" + yr]
    else:
        lo = str(np.datetime64(d[pos]) - np.timedelta64(PAST_DAYS, "D"))
        bands = np.where((d >= lo) & (d <= d[pos]))[0]
        cmap = _S["class_past"]
    return bands, int(np.where(bands == pos)[0][0]), cmap


def _one(task):
    import crystal
    import fp_scoring
    t, date, k, seed, qidx, gt, variant = task
    bands, bt, cmap = _window(t, variant)
    ntl = _S["ntl"][bands].copy()
    ntl[bt].reshape(-1)[qidx] = np.nan                      # hide the withheld truth
    qf = _S["qf"][bands].copy()
    dmask = crystal.mask_mostly_cloudy_img(crystal.add_outlier_to_dailymask(ntl, qf, t=2), pct=0.8)
    dmask[bt].reshape(-1)[qidx] = 3                         # pixels to estimate
    out = crystal.crystal_multi_input(ntl, cmap, bt, dmask, similar_pix_num_min=7,
                                      max_windowsize=0.3, input_imgs_n=5)
    pr = out[0].reshape(-1)[qidx]
    filled = np.isfinite(pr)
    row = [t, date, k, seed, int(qidx.size), f"{filled.mean():.6f}"]
    if filled.sum() >= 8:
        m = fp_scoring.metrics(pr[filled], gt[filled])
        row += [m["N"]] + [f"{m[c]:.6f}" for c in COLS[7:]]
    else:
        row += [int(filled.sum())] + ["nan"] * (len(COLS) - 7)
    return row, (t, seed, np.packbits(filled))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("published", "pastonly"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="timing test: first N tasks only")
    a = ap.parse_args()

    import crystal                                        # fail here, not inside the pool
    import fp_scoring
    z = np.load(HERE / "data" / "crystal_stack.npz")
    _S.update(dates=z["dates"].astype(str), ntl=z["ntl"], qf=z["qf"],
              class_2024=z["class_2024"], class_2025=z["class_2025"], class_past=z["class_past"],
              pos={int(f): i for i, f in enumerate(z["frame_idx"])})
    tasks = []
    for t, date, avail, truth_r, ms in fp_scoring.bank():
        assert t in _S["pos"], f"test frame {t} ({date}) missing from crystal_stack.npz"
        for k, seed, is_s in ms:
            tasks.append((t, date, k, seed, avail[~is_s], truth_r[~is_s], a.variant))
    tasks = tasks[a.shard::a.nshards]
    if a.limit:
        tasks = tasks[:a.limit]

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{a.variant}_shard{a.shard}of{a.nshards}" if not a.limit else \
        OUT / f"{a.variant}_timing"
    done = set()
    csv_path = Path(f"{stem}.csv")
    if csv_path.exists() and not a.limit:                  # resumable
        done = {(int(r["frame_idx"]), int(r["seed"])) for r in csv.DictReader(open(csv_path))}
        tasks = [x for x in tasks if (x[0], x[3]) not in done]
    print(f"[crystal] variant={a.variant} shard {a.shard}/{a.nshards}: {len(tasks)} tasks "
          f"({len(done)} done) on {a.workers} workers", flush=True)

    new = not csv_path.exists() or a.limit
    fh = open(csv_path, "w" if new else "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(COLS)
    cov = {}
    t0, n = time.time(), 0
    with mp.Pool(a.workers, initializer=_init) as pool:
        for row, (t, seed, bits) in pool.imap_unordered(_one, tasks, chunksize=1):
            w.writerow(row); n += 1
            cov[f"{t}_{seed}"] = bits
            if n % 20 == 0 or n == len(tasks):
                fh.flush()
                np.savez_compressed(f"{stem}_cov_part.npz", **cov)
                rate = n / (time.time() - t0)
                print(f"[crystal] {n}/{len(tasks)}  {rate * 3600:.0f} tasks/h  "
                      f"ETA {(len(tasks) - n) / rate / 3600:.2f} h", flush=True)
    fh.close()
    prev = dict(np.load(f"{stem}_cov.npz")) if Path(f"{stem}_cov.npz").exists() else {}
    prev.update(cov)
    np.savez_compressed(f"{stem}_cov.npz", **prev)
    Path(f"{stem}_cov_part.npz").unlink(missing_ok=True)
    print(f"[crystal] done {n} tasks in {(time.time() - t0) / 60:.1f} min -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
