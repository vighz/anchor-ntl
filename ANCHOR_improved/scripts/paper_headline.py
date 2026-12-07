#!/usr/bin/env python
"""paper_headline.py: rebuild the paper's Columbus headline rows from the shipped per-case scores.

No GPU, no data download, no model: this reads per-case CSVs that are in the repository and
recomputes, with the same code that produced the paper's tables,

  * Benchmark A (track A, CMViT's own test: 171 nights x 50 frozen masks = 8,550 cases) and
    Benchmark B (track B, real transplanted clouds: 81 nights x 35 masks = 2,835 cases, and its
    567-case subset with >= 80 % of the tile missing): median R^2 (COD), MAE, RMSE and bias,
    as mean +- sd over the three seeds of the per-seed medians;
  * the paired comparison against CMViT-924 and NASA's temporal composite: per test night, the
    case scores are averaged over seeds and masks, the difference ANCHOR - X is averaged over
    nights, and its 95 % interval comes from a 7-night moving-block bootstrap (10,000
    resamples, rng seed 0).

Rows (names as in the paper):
  ANCHOR                                   S20E2s, seeds 42/43/44  (results/paper/columbus/S20E2s_seed*_full)
  ANCHOR, same input as CMViT (Last_30)    ANCHOR_composite, seeds 42/43/44 (.../ANCHOR_composite_seed*_full)
  CMViT                                    released checkpoint 924 + shipped Last_30
                                           (track A: results/cmvit_test/metrics_cmvit924.csv; track B:
                                           results/paper/columbus/trackb_reference/cmvit_trackb_native.npz)
  NASA temporal                            the shipped Last_30 composite scored as a prediction
                                           (results/cmvit_test/metrics_nasa30.csv; cmvit_trackb.npz)

Provenance. ``summ``, ``night_mean``, ``paired``, ``_std``, ``_from_sums``, ``fmt`` and
``md_table`` are copied verbatim from the paper's table script
(workspace ANCHOR_improved/reports/baselines24/scripts/analyze_baselines24.py) and
``block_bootstrap`` from ANCHOR_improved/scripts/compile_results.py. ``--check`` asserts that
every recomputed number equals the paper's stored tables in results/paper/tables/
(B24_tables.json, B24_significance.json, A25_tables25.json, A25_significance25.json).

    python ANCHOR_improved/scripts/paper_headline.py            # print the tables
    python ANCHOR_improved/scripts/paper_headline.py --check    # and compare with the paper's
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]                  # anchor-ntl/
COL = REPO / "results" / "paper" / "columbus"
TAB = REPO / "results" / "paper" / "tables"
CMVIT_TEST = REPO / "results" / "cmvit_test"
SEEDS = (42, 43, 44)
SAME_INPUT = "ANCHOR, same input as CMViT (shipped Last_30)"
# key of the same-input row in the stored tables (A25_*.json); kept as written by the paper's scripts
SAME_INPUT_KEY = "ANCHOR_composite"


# ── verbatim from compile_results.py ──────────────────────────────────────────────────────────
def block_bootstrap(a: dict, b: dict, block_days=7, n=10000, seed=0):
    """Paired per-night difference a - b; moving-block bootstrap over date-sorted nights."""
    dates = sorted(set(a) & set(b))
    diff = np.array([a[d] - b[d] for d in dates])
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(diff) / block_days))
    starts = rng.integers(0, max(1, len(diff) - block_days + 1), size=(n, nb))
    idx = (starts[..., None] + np.arange(block_days)).reshape(n, -1)[:, : len(diff)]
    boots = diff[idx].mean(1)
    return float(diff.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), len(dates)


# ── verbatim from analyze_baselines24.py ──────────────────────────────────────────────────────
def _std(df, n_eval=None, cov=None):
    out = pd.DataFrame({"date": df["date"].astype(str).values, "iter": df["iter"].astype(int).values})
    for c in ("R2_COD", "MAE", "RMSE", "Bias"):
        out[c] = pd.to_numeric(df[c], errors="coerce").values
    if "n_query" in df.columns:
        ne = df["n_query"].astype(float).values
        cv = df["coverage"].astype(float).values
    else:
        ne = df["N"].astype(float).values if n_eval is None else n_eval
        cv = np.ones(len(df)) if cov is None else cov
    out["n_eval"], out["cov_n"] = ne, cv * ne
    return out


def _from_sums(z, arm, n_cases):
    S = z[f"S_{arm}"]                                               # [n, se, sae, sse, sy, syy] per case
    with np.errstate(invalid="ignore", divide="ignore"):
        sst = S[:, 5] - S[:, 4] ** 2 / S[:, 0]
        df = pd.DataFrame({"date": z["date"].astype(str), "iter": z["k"].astype(int),
                           "R2_COD": 1 - S[:, 3] / sst, "MAE": S[:, 2] / S[:, 0], "RMSE": np.sqrt(S[:, 3] / S[:, 0]),
                           "Bias": S[:, 1] / S[:, 0], "n_eval": S[:, 0], "cov_n": S[:, 0]})
    assert len(df) == n_cases
    return df


def summ(dfs, sel=None):
    """Absolute row: mean ± sd over runs of the per-run median (and IQR of R2), plus pooled coverage."""
    if dfs is None:
        return None
    per = []
    for d in dfs:
        x = d if sel is None else d[sel]
        r2 = x["R2_COD"].values
        per.append({"R2": np.nanmedian(r2), "Q1": np.nanpercentile(r2, 25), "Q3": np.nanpercentile(r2, 75),
                    "MAE": np.nanmedian(x["MAE"]), "RMSE": np.nanmedian(x["RMSE"]), "Bias": np.nanmedian(x["Bias"]),
                    "cov": x["cov_n"].sum() / x["n_eval"].sum(), "n_cases": int(len(x)),
                    "n_scored": int(np.isfinite(r2).sum())})
    out = {"runs": len(per)}
    for k in ("R2", "Q1", "Q3", "MAE", "RMSE", "Bias", "cov"):
        v = np.array([p[k] for p in per])
        out[k] = float(v.mean())
        out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
    out["n_cases"], out["n_scored"] = per[0]["n_cases"], per[0]["n_scored"]
    out["per_run_R2"] = [float(p["R2"]) for p in per]
    return out


def night_mean(dfs, col, ok):
    x = np.nanmean(np.stack([d[col].values for d in dfs]), 0)        # per case, mean over runs
    d0 = dfs[0]["date"].values
    s = pd.Series(np.where(ok, x, np.nan)).groupby(d0).mean()
    return {k: float(v) for k, v in s.items() if np.isfinite(v)}


def paired(A, X, sel=None):
    if A is None or X is None:
        return None
    n = len(A[0])
    ok = np.ones(n, bool) if sel is None else np.asarray(sel)
    for d in A + X:
        ok &= np.isfinite(d["R2_COD"].values) & np.isfinite(d["MAE"].values)
    out = {"cases": int(ok.sum()), "cases_dropped_unscored": int((np.ones(n, bool) if sel is None else np.asarray(sel)).sum() - ok.sum())}
    for col, better in (("R2_COD", 1), ("MAE", -1)):
        a, x = night_mean(A, col, ok), night_mean(X, col, ok)
        mean, lo, hi, nn = block_bootstrap(a, x)
        dates = sorted(set(a) & set(x))
        won = float(np.mean([better * (a[d] - x[d]) > 0 for d in dates]))
        out[col] = {"night_mean_delta": mean, "ci95": [lo, hi], "nights": nn, "nights_won_by_ANCHOR": won}
    return out


def fmt(r, k, nd=4):
    if r is None or r.get(k) is None or not np.isfinite(r[k]):
        return "—"
    s = f"{r[k]:.{nd}f}"
    if r.get(k + "_sd") is not None:
        s += f" ± {r[k + '_sd']:.{nd}f}"
    return s


def md_table(T, title_col="method", na=None):
    """na: {method: text} shown instead of "pending" for rows that will never exist (e.g. unreleased CMViT fine-tunes)."""
    na = na or {}
    L = [f"| {title_col} | runs | median R² [IQR] | median MAE | median RMSE | median bias | coverage |",
         "|---|---|---|---|---|---|---|"]
    for m, r in T.items():
        if r is None:
            L.append(f"| {m} | — | {na.get(m, 'pending')} | | | | |")
            continue
        iqr = f"[{r['Q1']:.3f}, {r['Q3']:.3f}]"
        L.append(f"| {m} | {r['runs']} | {fmt(r, 'R2')} {iqr} | {fmt(r, 'MAE', 3)} | {fmt(r, 'RMSE', 3)} | {fmt(r, 'Bias', 3)} | "
                 f"{100 * r['cov']:.2f} % |")
    return "\n".join(L)


# ── loading (same files and alignment rule as the paper's script) ─────────────────────────────
def _runs(model: str, split: str):
    return [_std(pd.read_csv(COL / f"{model}_seed{s}_full" / f"metrics_{split}.csv")) for s in SEEDS]


def load(bank: str):
    """{row name: [per-case DataFrame per run]} for bank "A" or "B", aligned on ANCHOR's case order."""
    split = {"A": "test", "B": "trackb"}[bank]
    M = {"ANCHOR": _runs("S20E2s", split), SAME_INPUT: _runs("ANCHOR_composite", split)}
    if bank == "A":
        M["CMViT"] = [_std(pd.read_csv(CMVIT_TEST / "metrics_cmvit924.csv"))]
        M["NASA temporal"] = [_std(pd.read_csv(CMVIT_TEST / "metrics_nasa30.csv"))]
    else:
        ref = COL / "trackb_reference"
        M["CMViT"] = [_from_sums(np.load(ref / "cmvit_trackb_native.npz"), "orig", 2835)]   # CMViT's native 75 % rule
        M["NASA temporal"] = [_from_sums(np.load(ref / "cmvit_trackb.npz"), "nasa30", 2835)]
    keys = M["ANCHOR"][0][["date", "iter"]].values
    for m, dfs in M.items():
        for d in dfs:
            assert len(d) == len(keys) and (d[["date", "iter"]].values == keys).all(), (bank, m)
    return M


def compute():
    MA, MB = load("A"), load("B")
    miss = pd.read_csv(COL / "S20E2s_seed42_full" / "metrics_trackb.csv")["missing_frac"].values
    b80 = miss >= 0.8
    sets = {"track_A": (MA, None), "track_B_all": (MB, None), "track_B_80": (MB, b80)}
    tables = {k: {m: summ(M[m], sel) for m in ("NASA temporal", "CMViT", "ANCHOR", SAME_INPUT)}
              for k, (M, sel) in sets.items()}
    sig = {k: {"ANCHOR": {x: paired(M["ANCHOR"], M[x], sel) for x in ("CMViT", "NASA temporal")},
               SAME_INPUT: {x: paired(M[SAME_INPUT], M[x], sel) for x in ("CMViT", "NASA temporal")}}
           for k, (M, sel) in sets.items()}
    return tables, sig, int(b80.sum())


def check(tables, sig) -> int:
    """Compare with the paper's stored tables. Returns the number of mismatches."""
    b24t = json.loads((TAB / "B24_tables.json").read_text())
    b24s = json.loads((TAB / "B24_significance.json").read_text())["sets"]
    a25t = json.loads((TAB / "A25_tables25.json").read_text())
    a25s = json.loads((TAB / "A25_significance25.json").read_text())["sets"]
    bad = 0

    def same(x, y, where):
        nonlocal bad
        if isinstance(x, dict):
            for k in x:
                if k in y:
                    same(x[k], y[k], f"{where}.{k}")
        elif isinstance(x, list):
            for i, (u, v) in enumerate(zip(x, y)):
                same(u, v, f"{where}[{i}]")
        elif x is None or y is None:
            if (x is None) != (y is None):
                bad += 1
                print("MISMATCH", where, x, y)
        elif not np.isclose(float(x), float(y), rtol=0, atol=1e-12):
            bad += 1
            print("MISMATCH", where, x, y)

    for st in tables:
        for m in ("NASA temporal", "CMViT", "ANCHOR"):
            same(tables[st][m], b24t[st][m], f"{st}/{m}")
        same(tables[st][SAME_INPUT], a25t[st][SAME_INPUT_KEY], f"{st}/{SAME_INPUT}")
        for x in ("CMViT", "NASA temporal"):
            same(sig[st]["ANCHOR"][x], b24s[st][x], f"sig/{st}/ANCHOR-{x}")
            s = dict(sig[st][SAME_INPUT][x])
            for c in ("R2_COD", "MAE"):        # A25 names the won share after the composite
                s[c] = {("nights_won_by_composite" if k == "nights_won_by_ANCHOR" else k): v for k, v in s[c].items()}
            same(s, a25s[st][x], f"sig/{st}/{SAME_INPUT_KEY}-{x}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="assert equality with results/paper/tables/*.json")
    a = ap.parse_args()
    tables, sig, n80 = compute()
    titles = {"track_A": "Benchmark A (track A, 8,550 cases)", "track_B_all": "Benchmark B (track B, 2,835 cases)",
              "track_B_80": f"Benchmark B, >= 80 % missing ({n80} cases)"}
    for st, T in tables.items():
        print(f"\n## {titles[st]}\n\n{md_table(T)}\n")
        for left in ("ANCHOR", SAME_INPUT):
            for x, p in sig[st][left].items():
                r, m = p["R2_COD"], p["MAE"]
                print(f"- {left} - {x}: dR2 {r['night_mean_delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}], "
                      f"dMAE {m['night_mean_delta']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}], "
                      f"R2 better on {100 * r['nights_won_by_ANCHOR']:.0f} % of {r['nights']} nights")
    if a.check:
        bad = check(tables, sig)
        print(f"\ncheck against the paper's tables: {'all equal' if not bad else f'{bad} mismatches'}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
