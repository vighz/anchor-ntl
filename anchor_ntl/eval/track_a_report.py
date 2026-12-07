"""Track A zero-shot report: every method's per-instance CSV -> results/track_a/TRACK_A_ZEROSHOT.md.
Cells = median over instances (mean +/- sd over seeds for ANCHOR). Paired columns compare
ANCHOR with CMViT-924 (city normalisation, the Table 4 setup) on identical (scene, seed) pairs.

    python -m anchor_ntl.eval.track_a_report
"""
from __future__ import annotations

import csv

import numpy as np

from anchor_ntl.config import RESULTS, WORKSPACE

LOC = RESULTS / "track_a"
OSC = RESULTS / "track_a_osc"
OLD = RESULTS / "track_a_anchor200"
FPT = WORKSPACE / "fusion-prior-ablation-ntl" / "results" / "test"
CITIES = ["columbus", "phoenix", "dfw", "cairo", "paris", "xian"]
K = ("R2_COD", "RMSE", "MAE", "Bias")


def load(p):
    r = list(csv.DictReader(open(p)))
    return {(x["date"], x["seed"]): {k: float(x[k]) for k in K} for x in r}


def files(city):
    if city == "columbus":
        return dict(anchor=[FPT / f"metrics_p30_ep200_retr32lin_simple__attention_seed{s}.csv" for s in range(3)],
                    anchor200=[FPT / f"metrics_p30_ep200__attention_seed{s}.csv" for s in range(3)],
                    cmvit=FPT / "metrics_cmvit_ckpt924.csv", cmvit_city=FPT / "metrics_cmvit_ckpt924.csv",
                    nasa30=FPT / "metrics_nasa30.csv", prior=FPT / "metrics_prior_strict.csv")
    return dict(anchor=[OSC / city / f"metrics_anchor_seed{s}.csv" for s in range(3)],
                anchor200=[OLD / city / f"metrics_anchor200_seed{s}.csv" for s in range(3)],
                cmvit=LOC / city / "metrics_cmvit924.csv", cmvit_city=LOC / city / "metrics_cmvit924_citynorm.csv",
                nasa30=LOC / city / "metrics_nasa30.csv", prior=LOC / city / "metrics_prior.csv")


def med(d):
    return {k: float(np.median([v[k] for v in d.values()])) for k in K}


def main():
    rows, paired, summary = [], [], {}
    for c in CITIES:
        f = files(c)
        ref = load(f["cmvit_city"])
        an = [load(p) for p in f["anchor"]]
        ms = np.array([[med(a)[k] for k in K] for a in an])
        old = np.array([[med(load(p))[k] for k in K] for p in f["anchor200"]])
        dm_files = [OSC / c / f"metrics_anchor_distmatch_seed{s}.csv" for s in range(3)]
        dm = [load(p) for p in dm_files] if all(p.exists() for p in dm_files) else None
        cells = {"ANCHOR (main, retrieval)": (ms.mean(0), ms.std(0, ddof=1)),
                 "ANCHOR-200 (previous)": (old.mean(0), old.std(0, ddof=1)),
                 "CMViT-924, city norm" + (" (= Columbus)" if c == "columbus" else ""): (np.array([med(ref)[k] for k in K]), None),
                 "CMViT-924, Columbus norm": (np.array([med(load(f["cmvit"]))[k] for k in K]), None),
                 "NASA-30 (shipped Last_30)": (np.array([med(load(f["nasa30"]))[k] for k in K]), None),
                 "Prior alone (strict p30)": (np.array([med(load(f["prior"]))[k] for k in K]), None)}
        if dm:
            dms = np.array([[med(x)[k] for k in K] for x in dm])
            cells = {"ANCHOR + city norm (dist match)": (dms.mean(0), dms.std(0, ddof=1)), **cells}
        for name, (m, sd) in cells.items():
            rows.append((c, name, m, sd))
        # paired vs CMViT city norm, per seed then mean +/- sd
        dR2, dRMSE, win = [], [], []
        for a in an:
            keys = sorted(set(a) & set(ref))
            d = np.array([a[k]["R2_COD"] - ref[k]["R2_COD"] for k in keys])
            dr = np.array([a[k]["RMSE"] - ref[k]["RMSE"] for k in keys])
            dR2.append(np.median(d)); dRMSE.append(np.median(dr)); win.append((d > 0).mean())
        paired.append((c, "ANCHOR", len(keys), np.mean(dR2), np.std(dR2, ddof=1), np.mean(dRMSE), np.mean(win), min(win), max(win)))
        if dm:
            dR2, dRMSE, win = [], [], []
            for a in dm:
                keys = sorted(set(a) & set(ref))
                d = np.array([a[k]["R2_COD"] - ref[k]["R2_COD"] for k in keys])
                dr = np.array([a[k]["RMSE"] - ref[k]["RMSE"] for k in keys])
                dR2.append(np.median(d)); dRMSE.append(np.median(dr)); win.append((d > 0).mean())
            paired.append((c, "ANCHOR + city norm", len(keys), np.mean(dR2), np.std(dR2, ddof=1), np.mean(dRMSE), np.mean(win), min(win), max(win)))
        summary[c] = dict(anchor=ms.mean(0)[0], cmvit=med(ref)["R2_COD"])

    L = ["# Track A zero-shot — the CMViT paper's protocol in all six cities", "",
         "Every model is trained on **Columbus only**. Test = each city's CMViT test scenes "
         "(after the CMViT training cut-off) × 50 CMViT cloud masks; truth = finite radiance in "
         "masked patches; R² = COD. ANCHOR = `p30_ep200_retr32lin_simple__attention` (3 seeds, "
         "mean ± sd of per-seed medians). CMViT-924 'city norm' = city-specific mean/std "
         "(reproduces the manuscript's Table 4); 'Columbus norm' = the publication code's default.", "",
         "| city | method | R²_COD | RMSE | MAE | Bias |", "|---|---|---|---|---|---|"]
    for c, name, m, sd in rows:
        fmt = (lambda i, p: f"{m[i]:.{p}f} ± {sd[i]:.{p}f}") if sd is not None else (lambda i, p: f"{m[i]:.{p}f}")
        L.append(f"| {c} | {name} | {fmt(0, 4)} | {fmt(1, 3)} | {fmt(2, 3)} | {fmt(3, 3)} |")
    L += ["", "## ANCHOR vs CMViT-924 (city norm), paired per instance", "",
          "| city | ANCHOR row | instances | median ΔR²_COD (mean ± sd over seeds) | median ΔRMSE | ANCHOR wins (mean, min–max over seeds) |",
          "|---|---|---|---|---|---|"]
    for c, who, n, d, dsd, dr, w, wlo, whi in paired:
        L.append(f"| {c} | {who} | {n} | {d:+.4f} ± {dsd:.4f} | {dr:+.3f} | {100*w:.1f} % ({100*wlo:.1f}–{100*whi:.1f}) |")
    (LOC / "TRACK_A_ZEROSHOT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
