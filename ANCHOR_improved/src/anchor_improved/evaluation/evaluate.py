"""anchor_improved/evaluation/evaluate.py — score a predictor on the val or test bank.

Test bank = the established track-A test (anchor_ntl.eval.cmvit_test.cases: CMViT's 171 test
nights x 50 frozen masks = 8,550 cases; hidden = finite pixels in masked 2x2 patches). Val bank
= the same protocol on the 192 val nights x ``eval.val_bank_masks`` masks (CMViT generator,
ratio 0.75, seeds 33.. — the test's generator and seeds, on val nights), used for model
selection. Per case the OFFICIAL metric function (cmvit_test.metrics) is used, plus median /
P90 / P95 absolute error, Pearson r, and the same metrics for P30 alone on the same pixels.

Outputs (atomic): metrics_<split>.csv (official columns + extras, one row per case, frozen
order), metrics_<split>.json (summary: median-over-cases headline as the established tables,
pixel-micro pooled, per-date macro, strata), optional saved prediction maps.

Paper results: split "test" = Benchmark A (track A); split "trackb" = Benchmark B (track B,
frozen/evalset_test_<city>.*). Other cities are scored zero-shot by scripts/eval_geography.py,
or with a fine-tuned run's own configuration (data.city) by scripts/evaluate.py.
"""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from anchor_improved.data.batches import collate
from anchor_improved.paths import use_anchor_ntl

use_anchor_ntl()
from anchor_ntl.eval.cmvit_test import COLS, cases as official_cases, city_mu, metrics as official_metrics  # noqa: E402
from anchor_ntl.masks.cmvit_mask import is_visible  # noqa: E402

EXTRA = ["MedAE", "P90AE", "P95AE", "Pearson_r", "MAE_p30", "RMSE_p30", "R2_COD_p30", "Bias_p30", "missing_frac", "latency_ms"]
P30_BINS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, np.inf]          # radiance of P30 (fixed physical edges)
DIST_BINS_KM = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, np.inf]
MISS_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]


def val_cases(city, n_masks: int):
    """Val nights x n_masks CMViT masks (ratio 0.75, seeds 33..), the test generator on val."""
    for t in city.split["val"].tolist():
        avail = city.available(t)
        truth_all = city.radiance(city.frame(t).reshape(-1)[avail])
        for k in range(n_masks):
            seed = 33 + k
            vis = is_visible(avail, city.H, city.W, 0.75, seed)
            if vis.sum() < 8 or (~vis).sum() < 64:
                continue
            yield t, city.dates[t], k, seed, avail[vis], avail[~vis], truth_all[~vis]


def test_cases(city):
    yield from official_cases(city.fs)


TRACKB_KIND = {}


def trackb_cases(city, bank: str = "test"):
    """Track B (established real-cloud bank, frozen/evalset_test_<city>.*): 81 test anchors x
    35 transplanted masks (real_curve / real_natural / real_xcity / synth_noise / synth_box),
    observed = anchor strict-clear AND NOT mask, evaluation = strict-clear AND mask. Used as
    the heavy-cloud stress test (F03); never for model selection.
    bank="val" -> frozen/evalset_val_<city>.* (split "valb": the same construction on val
    anchors, 3,185 cases), the selection bank for missingness-dependent rules."""
    import csv as _csv
    from anchor_improved.paths import FROZEN
    rows = list(_csv.DictReader(open(FROZEN / f"evalset_{bank}_{city.city}.csv")))
    z = np.load(FROZEN / f"evalset_{bank}_{city.city}.npz")
    n = city.H * city.W
    date_to_t = {d: i for i, d in enumerate(city.dates)}
    for j, r in enumerate(rows):
        t = date_to_t[r["anchor_date"]]
        obs = np.flatnonzero(np.unpackbits(z["observed_packed"][j])[:n])
        ev = np.flatnonzero(np.unpackbits(z["eval_packed"][j])[:n])
        TRACKB_KIND[j] = r["kind"]
        truth = city.radiance(city.frame(t).reshape(-1)[ev])
        yield t, r["anchor_date"], j, -1, obs, ev, truth


def model_predictor(model, builder, device, block=8192):
    """(t, vis, hid) -> radiance (n_hid,). Encoders run once; queries decoded in blocks."""
    model.eval()

    @torch.no_grad()
    def predict(t, vis, hid, seed=None):
        b = collate([builder.build(t, vis, hid, with_truth=False)])
        b = {k: v.to(device) for k, v in b.items()}
        ctx = model.encode(b)
        out = np.empty(hid.size, np.float32)
        alpha = np.empty(hid.size, np.float32)
        for i in range(0, hid.size, block):
            o = model.decode(ctx, b, slice(i, i + block))
            out[i:i + block] = o["y"][0, :, 0].float().cpu().numpy()
            alpha[i:i + block] = o["alpha"][0, :, 0].float().cpu().numpy()
        predict.last_alpha = alpha
        return builder.c.radiance(out).astype(np.float32)
    predict.last_alpha = None
    return predict


def _extras(pred, truth, prior):
    e = pred.astype(np.float64) - truth
    ae = np.abs(e)
    r = np.corrcoef(pred, truth)[0, 1] if pred.std() > 0 and truth.std() > 0 else np.nan
    ep = prior.astype(np.float64) - truth
    sst = float(((truth - truth.mean()) ** 2).sum())
    return {"MedAE": float(np.median(ae)), "P90AE": float(np.quantile(ae, 0.9)),
            "P95AE": float(np.quantile(ae, 0.95)), "Pearson_r": float(r),
            "MAE_p30": float(np.abs(ep).mean()), "RMSE_p30": float(np.sqrt((ep ** 2).mean())),
            "R2_COD_p30": 1.0 - float((ep ** 2).sum()) / sst if sst > 0 else np.nan,
            "Bias_p30": float(ep.mean())}


def score(predictor, city, split: str, out_dir: Path, n_val_masks=5, limit_scenes=None,
          save_scenes: int = 0, tag="", log=print, keep=None):
    """keep: optional predicate on the case index k (e.g. a fixed subsample of a bank)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mu = city_mu(city.city)
    gen = {"val": lambda: val_cases(city, n_val_masks), "test": lambda: test_cases(city),
           "trackb": lambda: trackb_cases(city), "valb": lambda: trackb_cases(city, "val")}[split]()
    rows = []
    pool = defaultdict(float)
    strata = defaultdict(lambda: defaultdict(float))
    by_date = defaultdict(list)
    saved = 0
    t0 = time.time()
    scenes, last = 0, None
    H, W = city.H, city.W
    for t, d, k, seed, vis, hid, truth in gen:
        if d != last:
            scenes, last = scenes + 1, d
            if limit_scenes and scenes > limit_scenes:
                break
            if scenes % 25 == 1:
                log(f"  [eval {split}{tag}] scene {scenes}, {len(rows)} cases, {(time.time() - t0) / 60:.1f} min")
        if keep is not None and not keep(k):
            continue
        c0 = time.time()
        pred = np.asarray(predictor(t, vis, hid, seed), np.float32)
        lat = (time.time() - c0) * 1000
        prior = city.radiance(np.asarray(city.p30[t]).reshape(-1)[hid]).astype(np.float32)
        m = official_metrics(pred, truth, mu)
        ok = np.isfinite(pred) & np.isfinite(truth)
        assert ok.all(), "non-finite prediction"
        x = _extras(pred, truth.astype(np.float64), prior)
        miss = 1.0 - vis.size / (H * W)
        rows.append([t, d, k, seed, m["N"]] + [m[c] for c in COLS[5:]] + [x[c] for c in EXTRA[:8]] + [miss, lat])
        e = pred.astype(np.float64) - truth
        ep = prior.astype(np.float64) - truth
        pool["n"] += e.size
        pool["sae"] += np.abs(e).sum(); pool["sse"] += (e ** 2).sum(); pool["se"] += e.sum()
        pool["sae_p"] += np.abs(ep).sum(); pool["sse_p"] += (ep ** 2).sum()
        pool["sy"] += truth.sum(); pool["syy"] += (truth.astype(np.float64) ** 2).sum()
        by_date[d].append((m["MAE"], m["RMSE"], m["R2_COD"], x["MAE_p30"]))
        # strata (pixel level): P30 radiance bin, distance to nearest visible pixel
        pb = np.digitize(prior, P30_BINS) - 1
        for j in np.unique(pb):
            s = pb == j
            g = strata[f"p30_bin_{P30_BINS[j]}-{P30_BINS[j + 1]}"]
            g["n"] += s.sum(); g["sae"] += np.abs(e[s]).sum(); g["sse"] += (e[s] ** 2).sum(); g["sae_p"] += np.abs(ep[s]).sum()
        if vis.size:
            from scipy.spatial import cKDTree
            vr, vc = np.divmod(vis, W)
            hr, hc = np.divmod(hid, W)
            dist, _ = cKDTree(np.stack([vr, vc], 1)).query(np.stack([hr, hc], 1), k=1)
            dkm = dist * city.km_dy
            db = np.digitize(dkm, DIST_BINS_KM) - 1
            for j in np.unique(db):
                s = db == j
                g = strata[f"dist_km_{DIST_BINS_KM[j]}-{DIST_BINS_KM[j + 1]}"]
                g["n"] += s.sum(); g["sae"] += np.abs(e[s]).sum(); g["sse"] += (e[s] ** 2).sum(); g["sae_p"] += np.abs(ep[s]).sum()
        # strata (case level): missingness, season, weekday
        mb = int(np.digitize(miss, MISS_BINS) - 1)
        month = int(d[5:7])
        season = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(month, "SON")
        from datetime import date as _date
        wk = "weekend" if _date.fromisoformat(d).weekday() >= 5 else "weekday"
        snow = "snow" if city.qf_plane("snow", t).reshape(-1)[hid].mean() > 0.05 else "nosnow"
        keys = [f"missing_{MISS_BINS[mb]:.1f}-{min(MISS_BINS[mb + 1], 1.0):.1f}", f"season_{season}", f"day_{wk}", f"snow_{snow}"]
        if split in ("trackb", "valb"):
            keys += [f"kind_{TRACKB_KIND[k]}", f"kind_{TRACKB_KIND[k]}_missing_{MISS_BINS[mb]:.1f}"]
        for key in keys:
            g = strata[key]
            g["n"] += e.size; g["sae"] += np.abs(e).sum(); g["sse"] += (e ** 2).sum(); g["sae_p"] += np.abs(ep).sum()
            g["cases"] += 1
        if saved < save_scenes and k == 0:
            np.savez_compressed(out_dir / f"pred_{split}_{d}.npz", t=t, date=d, vis=vis, hid=hid,
                                pred=pred, truth=truth, prior=prior,
                                alpha=getattr(predictor, "last_alpha", None) if getattr(predictor, "last_alpha", None) is not None else np.array([]))
            saved += 1
    cols = COLS + EXTRA
    tmp = out_dir / f"metrics_{split}{tag}.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], r[4]] + [f"{v:.6f}" for v in r[5:]])
    tmp.rename(out_dir / f"metrics_{split}{tag}.csv")
    arr = {c: np.array([r[i] for r in rows], np.float64) for i, c in enumerate(cols) if i >= 4}
    n = pool["n"]
    ybar = pool["sy"] / n
    sst = pool["syy"] - n * ybar ** 2
    summary = {
        "split": split, "n_cases": len(rows), "n_scenes": len({r[1] for r in rows}),
        "n_pixels": int(n),
        "median": {c: float(np.nanmedian(arr[c])) for c in ("R2_COD", "R2", "MAE", "RMSE", "Bias", "MedAE", "P90AE", "P95AE", "Pearson_r", "MAE_p30", "RMSE_p30", "R2_COD_p30")},
        "mean": {c: float(np.nanmean(arr[c])) for c in ("R2_COD", "MAE", "RMSE", "Bias", "MAE_p30", "RMSE_p30")},
        "pooled": {"MAE": pool["sae"] / n, "RMSE": float(np.sqrt(pool["sse"] / n)), "Bias": pool["se"] / n,
                   "R2_COD": 1 - pool["sse"] / sst, "MAE_p30": pool["sae_p"] / n,
                   "RMSE_p30": float(np.sqrt(pool["sse_p"] / n))},
        "per_date_macro": {"MAE": float(np.mean([np.mean([v[0] for v in vs]) for vs in by_date.values()])),
                           "RMSE": float(np.mean([np.mean([v[1] for v in vs]) for vs in by_date.values()])),
                           "R2_COD": float(np.mean([np.nanmean([v[2] for v in vs]) for vs in by_date.values()]))},
        "latency_ms_per_case": float(np.mean(arr["latency_ms"])),
        "strata": {k: {"n_pixels": int(g["n"]), "cases": int(g.get("cases", 0)), "MAE": g["sae"] / g["n"],
                       "RMSE": float(np.sqrt(g["sse"] / g["n"])), "MAE_p30": g["sae_p"] / g["n"],
                       "improvement_mae_pct": 100 * (g["sae_p"] - g["sae"]) / g["sae_p"] if g["sae_p"] > 0 else None}
                   for k, g in sorted(strata.items())},
        "minutes": (time.time() - t0) / 60,
    }
    p = summary["pooled"]
    p["improvement_mae_pct"] = 100 * (p["MAE_p30"] - p["MAE"]) / p["MAE_p30"]
    p["improvement_rmse_pct"] = 100 * (p["RMSE_p30"] - p["RMSE"]) / p["RMSE_p30"]
    tmp = out_dir / f"metrics_{split}{tag}.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, default=float))
    tmp.rename(out_dir / f"metrics_{split}{tag}.json")
    log(f"[eval {split}{tag}] {len(rows)} cases: median R2_COD {summary['median']['R2_COD']:.4f} MAE {summary['median']['MAE']:.4f} "
        f"RMSE {summary['median']['RMSE']:.4f} | pooled MAE {p['MAE']:.4f} (P30 {p['MAE_p30']:.4f}, {p['improvement_mae_pct']:.2f}%)")
    return summary
