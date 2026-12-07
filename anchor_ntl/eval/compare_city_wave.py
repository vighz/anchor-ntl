"""The no-f_p and p30-only-query models (attention-only fusion) in CMViT's other cities: zero-shot
from the Columbus checkpoints in all five track-A cities, and fine-tuned (200 epochs, lr 2e-5,
from each Columbus seed) in the three cities CMViT released fine-tunes for (Phoenix, Paris,
Xi'an). Test = each city's CMViT test scenes x 50 CMViT masks, R2 = COD. Cells: median over
cases, mean +/- sd over seeds. Paired deltas are per case, within seed (single-run references
are paired with every seed).

    python -m anchor_ntl.eval.compare_city_wave
"""
from __future__ import annotations

import csv

import numpy as np

from anchor_ntl.config import PROJ, WORKSPACE

CT = PROJ / "results" / "cmvit_test"
TA, TAO = PROJ / "results" / "track_a", PROJ / "results" / "track_a_osc"
FPT = WORKSPACE / "fusion-prior-ablation-ntl" / "results" / "test"
K = ("R2_COD", "RMSE", "MAE", "Bias")
CITIES = ("columbus", "phoenix", "paris", "xian", "dfw", "cairo")
FT_CITIES = ("phoenix", "paris", "xian")
NAME = {"columbus": "Columbus", "phoenix": "Phoenix", "paris": "Paris", "xian": "Xi'an",
        "dfw": "DFW", "cairo": "Cairo"}
VARIANTS = (("no f_p", "attn_no_fp"), ("p30-only query", "attn_p30_query"))
ANCHOR, CMVIT_ZS, CMVIT_FT = "ANCHOR (main), zero-shot", "CMViT-924, city norm", "CMViT fine-tuned (ckpt-999)"


def rows(city):
    """(label, [csv paths]) in table order; missing files are dropped later."""
    s3 = range(3)
    if city == "columbus":
        r = [(ANCHOR.replace(", zero-shot", ""),
              [FPT / f"metrics_p30_ep200_retr32lin_simple__attention_seed{s}.csv" for s in s3])]
        r += [(f"{n} (trained here)", [CT / f"metrics_{run}_clean_seed{s}.csv" for s in s3])
              for n, run in VARIANTS]
        return r + [("CMViT-924", [FPT / "metrics_cmvit_ckpt924.csv"])]
    d = CT / city
    r = [(ANCHOR, [TAO / city / f"metrics_anchor_seed{s}.csv" for s in s3])]
    r += [(f"{n}, zero-shot", [d / f"metrics_{run}_clean_seed{s}.csv" for s in s3])
          for n, run in VARIANTS]
    r += [(f"{n}, fine-tuned", [d / f"metrics_{run}_clean_seed{s}_ft_{city}.csv" for s in s3])
          for n, run in VARIANTS]
    return r + [(CMVIT_ZS, [TA / city / "metrics_cmvit924_citynorm.csv"]),
                ("CMViT-924, Columbus norm", [TA / city / "metrics_cmvit924.csv"]),
                (CMVIT_FT, [d / "metrics_cmvit_ft.csv"]),
                ("NASA-30 (shipped Last_30)", [TA / city / "metrics_nasa30.csv"]),
                ("Prior alone (strict p30)", [TA / city / "metrics_prior.csv"])]


def pairs(city):
    if city == "columbus":
        return []
    p = []
    for n, _ in VARIANTS:
        zs, ft = f"{n}, zero-shot", f"{n}, fine-tuned"
        p += [(zs, ANCHOR), (zs, CMVIT_ZS)]
        if city in FT_CITIES:
            p += [(ft, zs), (ft, CMVIT_FT), (ft, ANCHOR)]
    return p


def load(p):
    return {(r["date"], r["seed"]): {k: float(r[k]) for k in K} for r in csv.DictReader(open(p))}


def med(d):
    return np.array([np.median([v[k] for v in d.values()]) for k in K])


def paired(a, b):
    keys = sorted(set(a) & set(b))
    d = np.array([a[k]["R2_COD"] - b[k]["R2_COD"] for k in keys])
    dr = np.array([a[k]["RMSE"] - b[k]["RMSE"] for k in keys])
    return float(np.median(d)), float(np.median(dr)), float((d > 0).mean())


def cell(runs):
    m = np.array([med(r) for r in runs])
    mu, sd = m.mean(0), (m.std(0, ddof=1) if len(runs) > 1 else None)
    return mu, (lambda i, p: f"{mu[i]:.{p}f}" + (f" ± {sd[i]:.{p}f}" if sd is not None else ""))


def main():
    data = {c: {n: [load(p) for p in ps if p.exists()] for n, ps in rows(c)} for c in CITIES}
    labels = ["ANCHOR (main)" if c == "columbus" else ANCHOR for c in CITIES]
    L = ["# No-f_p and p30-only-query models in CMViT's cities (zero-shot and fine-tuned)", "",
         __doc__.split("\n\n")[0].replace("\n", " "), "",
         "## Summary: median R²_COD (mean over seeds)", "",
         "| model | " + " | ".join(NAME[c] for c in CITIES) + " |",
         "|---|" + "---|" * len(CITIES)]
    summary = [ANCHOR] + [f"{n}, {w}" for w in ("zero-shot", "fine-tuned") for n, _ in VARIANTS] \
        + [CMVIT_ZS, CMVIT_FT, "NASA-30 (shipped Last_30)"]
    col = {ANCHOR: "ANCHOR (main)", "no f_p, zero-shot": "no f_p (trained here)",
           "p30-only query, zero-shot": "p30-only query (trained here)", CMVIT_ZS: "CMViT-924"}
    for n in summary:
        cells = []
        for c in CITIES:
            runs = data[c].get(col.get(n, n) if c == "columbus" else n, [])
            cells.append(f"{cell(runs)[0][0]:.4f}" if runs else "—")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    for c in CITIES:
        L += ["", f"## {NAME[c]}", "", "| model | seeds | R²_COD | RMSE | MAE | Bias |",
              "|---|---|---|---|---|---|"]
        for n, runs in data[c].items():
            if runs:
                _, f = cell(runs)
                L.append(f"| {n} | {len(runs)} | {f(0, 4)} | {f(1, 3)} | {f(2, 3)} | {f(3, 3)} |")
        # seed lists pair by position, so a run with a missing seed is left out of the pairing
        pr = [(a, b) for a, b in pairs(c) if len(data[c][a]) == 3
              and len(data[c][b]) in (1, 3)]
        if not pr:
            continue
        L += ["", "| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |",
              "|---|---|---|---|---|---|"]
        for a, b in pr:
            A, B = data[c][a], data[c][b]
            res = [paired(x, y) for x, y in zip(A, B)] if len(B) > 1 else [paired(x, B[0]) for x in A]
            L.append(f"| {a} | {b} | " + ", ".join(f"{r[0]:+.4f}" for r in res)
                     + f" | {np.mean([r[0] for r in res]):+.4f} | {np.mean([r[1] for r in res]):+.3f}"
                     f" | {100*np.mean([r[2] for r in res]):.1f} % |")
    out = CT / "CITY_WAVE.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
