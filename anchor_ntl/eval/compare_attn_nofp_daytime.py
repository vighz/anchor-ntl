"""Attention-only fusion without f_p (or with p30 alone in the pixel question), and the static
daytime layers (Sentinel-2 NDVI, AlphaEarth PCA-16) added to the no-f_p model, in the pixel
question or as encoder-2 channels. CMViT's Columbus test (171 scenes x 50 masks = 8,550
cases, R2 = COD). Cells: median over cases, mean +/- sd over 3 seeds. Paired deltas are per
case, within seed: the f_p arms vs attention-only ANCHOR (same trainer, same fusion), the
daytime arms vs attn_no_fp (their exact control).

    python -m anchor_ntl.eval.compare_attn_nofp_daytime
"""
from __future__ import annotations

import csv

import numpy as np

from anchor_ntl.config import PROJ, WORKSPACE

CT = PROJ / "results" / "cmvit_test"
FPT = WORKSPACE / "fusion-prior-ablation-ntl" / "results" / "test"
K = ("R2_COD", "RMSE", "MAE", "Bias")
clean = lambda run: [CT / f"metrics_{run}_clean_seed{s}.csv" for s in range(3)]
ATT, NOFP = "attention-only ANCHOR (f_p, 5 features)", "attention-only, no f_p"
ROWS = [
    (ATT, clean("fusion_attention_only")),
    ("attention-only, query = p30 only", clean("attn_p30_query")),
    (NOFP, clean("attn_no_fp")),
    ("no f_p + NDVI in the query", clean("attn_no_fp_query_ndvi")),
    ("no f_p + AlphaEarth-16 in the query", clean("attn_no_fp_query_aef16")),
    ("no f_p + NDVI in encoder 2", clean("attn_no_fp_e2_ndvi")),
    ("no f_p + AlphaEarth-16 in encoder 2", clean("attn_no_fp_e2_aef16")),
    ("ANCHOR (main), published checkpoints",
     [FPT / f"metrics_p30_ep200_retr32lin_simple__attention_seed{s}.csv" for s in range(3)]),
    ("CMViT-924 (published)", [FPT / "metrics_cmvit_ckpt924.csv"]),
]
PAIRS = [(ROWS[1][0], ATT), (NOFP, ATT)] + [(n, NOFP) for n, _ in ROWS[3:7]]


def load(p):
    return {(r["date"], r["seed"]): {k: float(r[k]) for k in K} for r in csv.DictReader(open(p))}


def med(d):
    return np.array([np.median([v[k] for v in d.values()]) for k in K])


def paired(a, b):
    keys = sorted(set(a) & set(b))
    d = np.array([a[k]["R2_COD"] - b[k]["R2_COD"] for k in keys])
    dr = np.array([a[k]["RMSE"] - b[k]["RMSE"] for k in keys])
    return float(np.median(d)), float(np.median(dr)), float((d > 0).mean())


def main():
    data = {n: [load(p) for p in ps if p.exists()] for n, ps in ROWS}
    cm = data["CMViT-924 (published)"][0]
    L = ["# Attention-only fusion without f_p, and daytime layers (Columbus, CMViT's test)", "",
         "| model | seeds | R²_COD | RMSE | MAE | Bias | wins vs CMViT |", "|---|---|---|---|---|---|---|"]
    for n, runs in data.items():
        if not runs:
            continue
        m = np.array([med(r) for r in runs])
        mu, sd = m.mean(0), (m.std(0, ddof=1) if len(runs) > 1 else None)
        f = lambda i, p: f"{mu[i]:.{p}f}" + (f" ± {sd[i]:.{p}f}" if sd is not None else "")
        w = "—" if n.startswith("CMViT") else f"{100*np.mean([paired(r, cm)[2] for r in runs]):.1f} %"
        L.append(f"| {n} | {len(runs)} | {f(0, 4)} | {f(1, 3)} | {f(2, 3)} | {f(3, 3)} | {w} |")
    L += ["", "## Paired, per case and within seed (arm minus reference)", "",
          "| arm | reference | seed 0 | seed 1 | seed 2 | mean ΔR²_COD | mean ΔRMSE | arm wins |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, ref in PAIRS:
        res = [paired(a, b) for a, b in zip(data[arm], data[ref])]
        if not res:
            continue
        cells = [f"{r[0]:+.4f}" for r in res] + ["—"] * (3 - len(res))
        L.append(f"| {arm} | {ref} | " + " | ".join(cells)
                 + f" | {np.mean([r[0] for r in res]):+.4f} | {np.mean([r[1] for r in res]):+.3f}"
                 f" | {100*np.mean([r[2] for r in res]):.1f} % |")
    out = CT / "ATTN_NOFP_DAYTIME.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
