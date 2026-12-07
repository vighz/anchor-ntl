"""Attention-only fusion (fusion_mlp: false) vs the ANCHOR lineage and CMViT on CMViT's
Columbus test (171 scenes x 50 masks = 8,550 cases, R2 = COD). Cells: median over cases,
mean +/- sd over 3 seeds. Paired deltas are per case, within seed, vs the clean-trainer
ANCHOR retrain (same trainer and recipe as the variant) and vs the published ANCHOR.

    python -m anchor_ntl.eval.compare_fusion_mlp
"""
from __future__ import annotations

import csv

import numpy as np

from anchor_ntl.config import PROJ, WORKSPACE

CT = PROJ / "results" / "cmvit_test"
FPT = WORKSPACE / "fusion-prior-ablation-ntl" / "results" / "test"
K = ("R2_COD", "RMSE", "MAE", "Bias")
ROWS = [
    ("ANCHOR, attention-only fusion (new)", [CT / f"metrics_fusion_attention_only_clean_seed{s}.csv" for s in range(3)]),
    ("ANCHOR (main), clean-trainer retrain", [CT / f"metrics_anchor_clean_seed{s}.csv" for s in range(3)]),
    ("ANCHOR (main), published checkpoints", [FPT / f"metrics_p30_ep200_retr32lin_simple__attention_seed{s}.csv" for s in range(3)]),
    ("retrieval + linear loss (before simplification)", [FPT / f"metrics_p30_ep200_retr32lin__attention_seed{s}.csv" for s in range(3)]),
    ("retrieval K=32 only", [FPT / f"metrics_p30_ep200_retr32__attention_seed{s}.csv" for s in range(3)]),
    ("ANCHOR-200 (attention fusion, no retrieval; previous best)", [FPT / f"metrics_p30_ep200__attention_seed{s}.csv" for s in range(3)]),
    ("CMViT-924 (published)", [FPT / "metrics_cmvit_ckpt924.csv"]),
]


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
    data = {n: [load(p) for p in ps] for n, ps in ROWS}
    cm = data["CMViT-924 (published)"][0]
    L = ["# Attention-only fusion vs the ANCHOR lineage and CMViT (Columbus, CMViT's test)", "",
         "| model | R²_COD | RMSE | MAE | Bias | wins vs CMViT |", "|---|---|---|---|---|---|"]
    for n, runs in data.items():
        m = np.array([med(r) for r in runs])
        mu, sd = m.mean(0), (m.std(0, ddof=1) if len(runs) > 1 else None)
        f = lambda i, p: f"{mu[i]:.{p}f}" + (f" ± {sd[i]:.{p}f}" if sd is not None else "")
        w = "—" if n.startswith("CMViT") else f"{100*np.mean([paired(r, cm)[2] for r in runs]):.1f} %"
        L.append(f"| {n} | {f(0, 4)} | {f(1, 3)} | {f(2, 3)} | {f(3, 3)} | {w} |")
    new = data[ROWS[0][0]]
    L += ["", "## Paired, per case and within seed (attention-only minus reference)", "",
          "| reference | seed | median ΔR²_COD | median ΔRMSE | attention-only wins |", "|---|---|---|---|---|"]
    for ref in (ROWS[1][0], ROWS[2][0]):
        for s, (a, b) in enumerate(zip(new, data[ref])):
            d, dr, w = paired(a, b)
            L.append(f"| {ref} | {s} | {d:+.4f} | {dr:+.3f} | {100*w:.1f} % |")
    out = CT / "FUSION_ATTENTION_ONLY.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
