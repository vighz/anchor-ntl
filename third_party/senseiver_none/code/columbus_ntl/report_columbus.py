"""columbus_ntl/report_columbus.py

Build the evaluation OUTPUTS for the masked-Columbus 2025 test, recreating the
reference paper's figures for our Senseiver model(s).  Consumes the pickle(s) written
by ``eval_columbus.py`` (``results/<name>/eval_runs.pkl``).

Produces (into --out_dir):
  * sensor_density_sweep_<date>.png      — page-20 analogue: rows = sensor% [20,40,60,80]
                          for one masked 2025 scene; cols = (a) masked input, (b) full-field
                          reconstruction, (c) Prediction-vs-Ground-Truth scatter with a
                          metrics box (N, R2, Bias, MAE, RMSE, NRMSE).
  * fullfield_reconstruction_by_model.png — page-22 analogue (scenes x methods): rows = N
                          scenes across cloud levels; cols = [Ground truth, Artificial gap,
                          <full-field reconstruction per model>].
  * accuracy_by_sensor_pct.md/.csv       — R2/MAE/RMSE/Bias (+N, NRMSE, avg #sensors) per
                          sensor% and overall, pooled over all frames x iterations, per model.

All metrics are on the QUERY (held-out) pixels only and in PHYSICAL RADIANCE: predictions
and truth are inverted with ``columbus_data.norm_to_radiance`` (the log1p+minmax transform
is nonlinear, so a scale factor is NOT valid — invert element-wise).

    python columbus_ntl/report_columbus.py \
        --runs senseiver=columbus_ntl/results/columbus \
        --out_dir columbus_ntl/results/columbus/figs

Multiple models (once phase-2 exists), evaluated with the SAME --seed so the frames and
sensor splits align:
    --runs none=columbus_ntl/results/none gate=columbus_ntl/results/gate
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "senseiver", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import columbus_data

# Paper CMViT reference (Columbus, Fig 6 of the reference PDF): R2 is Pearson-squared,
# metrics in raw radiance on the reconstructed (masked) pixels. RMSE not reported (they
# give NRMSE). Keyed by total-missingness %.
PAPER_CMVIT_COLUMBUS = {
    55: dict(N=26499, R2=0.868, MAE=4.103, RMSE=None, Bias=-2.341, NRMSE=0.895),
    65: dict(N=31515, R2=0.883, MAE=2.958, RMSE=None, Bias=-1.199, NRMSE=0.814),
    75: dict(N=36535, R2=0.892, MAE=2.020, RMSE=None, Bias=0.100, NRMSE=0.737),
}

# Paper reference for the SINGLE held-out Columbus scene 2024-08-17 (Table 1 / Fig 8 of the
# PDF), all at the 75% Orry mask. R2 = Pearson-squared; Bias/MAE/NRMSE in raw radiance.
# CAVEAT: these are scored on the INTERSECTION of pixels reconstructed by all three methods
# (CMViT/CRYSTAL/NASA). CRYSTAL fills only 68.56% of Columbus, so that intersection (Fig 8
# N=23258) is ~68% of the masked pixels and is NOT the same pixel set as OUR metrics, which
# score ALL masked-valid pixels. The closest metric-definition match to ours is Fig 6
# (all masked-valid, CMViT only), at an unstated date.
PAPER_TABLE1_COLUMBUS = {
    "CMViT (paper 2024-08-17)":   dict(pct=75, R2=0.87, MAE=1.73, RMSE=None, Bias=0.02, NRMSE=0.59),
    "CRYSTAL (paper 2024-08-17)": dict(pct=75, R2=0.78, MAE=2.30, RMSE=None, Bias=-0.76, NRMSE=0.78),
    "NASA (paper 2024-08-17)":    dict(pct=75, R2=0.63, MAE=3.10, RMSE=None, Bias=2.73, NRMSE=1.01),
}

# Honest caveats appended under the accuracy table whenever a paper reference is shown.
PAPER_CAVEATS = (
    "Notes on the paper comparison:\n"
    "- Our metrics are on ALL masked-valid (held-out available) pixels; the paper's Table-1/"
    "Fig-8 numbers are on the 3-method INTERSECTION (CMViT/CRYSTAL/NASA), ~68% coverage since "
    "CRYSTAL fills only 68.56% of Columbus (Fig-8 N=23258). The closest metric-definition match "
    "to ours is Fig 6 (all masked-valid, CMViT only), whose exact date is unstated.\n"
    "- Our NRMSE = RMSE/mean(GT); the paper's exact NRMSE normalization is not in the notebook.\n"
    "- Our models are ~0.1M-parameter coordinate models; CMViT is a purpose-built ViT.\n"
)

# NTL colormap; missing / held-out pixels (NaN) render as clean white (as in the paper)
CMAP = plt.get_cmap("inferno").copy()
CMAP.set_bad("white")


# ── data helpers ────────────────────────────────────────────────────────────────

def load_runs(run_specs):
    """['label=dir', ...] -> {label: results_dict}."""
    runs = {}
    for spec in run_specs:
        label, _, d = spec.partition("=")
        with open(Path(d) / "eval_runs.pkl", "rb") as fh:
            runs[label] = pickle.load(fh)
    return runs


def radiance(x, meta):
    return columbus_data.norm_to_radiance(x, meta)


def get_run(rec, pct, it=0):
    for r in rec["runs"]:
        if r["pct"] == pct and r["iter"] == it:
            return r
    return None


def to_grid(avail_idx, values, H, W):
    """Scatter per-available values back onto the full grid; blanks (NaN) elsewhere."""
    full = np.full(H * W, np.nan, np.float32)
    full[avail_idx] = values
    return full.reshape(H, W)


def grid_size(results):
    H, W = results["meta"]["grid"]
    return H * W


def inherent_miss(rec, grid):
    """Fraction of the WHOLE grid that is inherently masked (cloud/NaN) for this frame."""
    return 1.0 - rec["n_avail"] / grid


def select_frames(primary, dates, grid, mode, n, explicit, allowed=None, min_avail=2000):
    """Pick frames for the figures.

    explicit : list of 'YYYY-MM-DD' -> use exactly those (order preserved).
    mode 'spread'  : evenly spaced across inherent missingness (light->heavy).
    mode 'masked'  : the most inherently-masked frames (that still have content).
    mode 'clear'   : the least-masked frames.
    Frames with < min_avail available pixels are excluded (too empty to show).
    """
    frames = list(primary["frames"].keys())
    if allowed is not None:
        frames = [t for t in frames if t in allowed]
    if explicit:
        want = list(explicit)
        d2t = {dates[t]: t for t in frames}
        return [d2t[d] for d in want if d in d2t]
    cand = sorted((t for t in frames if primary["frames"][t]["n_avail"] >= min_avail),
                  key=lambda t: inherent_miss(primary["frames"][t], grid))  # asc miss
    if not cand:
        cand = sorted(frames, key=lambda t: inherent_miss(primary["frames"][t], grid))
    if mode == "clear":
        return cand[:n]
    if mode == "masked":
        return cand[-n:][::-1]
    idx = np.linspace(0, len(cand) - 1, min(n, len(cand))).round().astype(int)
    return [cand[i] for i in idx]


# ── metrics (radiance, query pixels) ────────────────────────────────────────────

def compute_metrics(pred_r, gt_r, r2="det"):
    """Radiance-space metrics. r2='det' = coefficient of determination (1-SSres/SStot);
    r2='pearson' = squared Pearson correlation (matches the Orry paper's notebook)."""
    diff = pred_r - gt_r
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((gt_r - gt_r.mean()) ** 2)) + 1e-12
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    if r2 == "pearson":
        r2v = float(pearsonr(pred_r, gt_r)[0]) ** 2 if pred_r.size > 1 else float("nan")
    else:
        r2v = 1.0 - ss_res / ss_tot
    return dict(N=int(diff.size), R2=r2v,
                MAE=float(np.mean(np.abs(diff))), RMSE=rmse,
                Bias=float(np.mean(diff)),
                NRMSE=rmse / (float(gt_r.mean()) + 1e-12))


def pool(results, pcts):
    """Pool query (pred,gt) radiance over all frames x iters for the given pct(s).

    pred is full-grid; query pixels are the held-out AVAILABLE ones (avail_idx[~is_sensor]).
    """
    meta = results["meta"]
    preds, gts, nsens = [], [], []
    want = set(pcts)
    for rec in results["frames"].values():
        avail = rec["avail_idx"]; tr = rec["truth"]
        for run in rec["runs"]:
            if run["pct"] not in want:
                continue
            q = ~run["is_sensor"]
            preds.append(radiance(run["pred"][avail[q]], meta))
            gts.append(radiance(tr[q], meta))
            nsens.append(int(run["is_sensor"].sum()))
    return (np.concatenate(preds), np.concatenate(gts),
            float(np.mean(nsens)) if nsens else float("nan"))


# ── metrics table ───────────────────────────────────────────────────────────────

def build_table(runs, out_dir, r2="det", paper_ref=None, level_col="sensor%"):
    cols = ["method", level_col, "avg #sensors", "N", "R2", "MAE", "RMSE", "Bias", "NRMSE"]
    rows = []
    for label, res in runs.items():
        pcts = sorted(res["sensor_pcts"])
        for pct in pcts:
            pr, gr, ans = pool(res, [pct])
            m = compute_metrics(pr, gr, r2=r2)
            rows.append([label, f"{pct}", f"{ans:.0f}", m["N"], m["R2"], m["MAE"],
                         m["RMSE"], m["Bias"], m["NRMSE"]])
        pr, gr, ans = pool(res, pcts)                     # overall
        m = compute_metrics(pr, gr, r2=r2)
        rows.append([label, "all", f"{ans:.0f}", m["N"], m["R2"], m["MAE"],
                     m["RMSE"], m["Bias"], m["NRMSE"]])
    if paper_ref == "columbus":                            # Fig-6 CMViT sweep (all masked-valid)
        for lvl in sorted(PAPER_CMVIT_COLUMBUS):
            m = PAPER_CMVIT_COLUMBUS[lvl]
            rows.append(["CMViT (paper)", f"{lvl}", "—", m["N"], m["R2"], m["MAE"],
                         m["RMSE"], m["Bias"], m["NRMSE"]])
    elif paper_ref == "columbus_table1":                   # Table-1 2024-08-17 (3-method intersection)
        for name, m in PAPER_TABLE1_COLUMBUS.items():
            rows.append([name, f"{m['pct']}", "—", "—", m["R2"], m["MAE"],
                         m["RMSE"], m["Bias"], m["NRMSE"]])

    def cell(v):
        if v is None:
            return "—"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    md = ["| " + " | ".join(cols) + " |",
          "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        md.append("| " + " | ".join(cell(v) for v in r) + " |")
    md_text = "\n".join(md) + "\n"
    if paper_ref in ("columbus", "columbus_table1"):
        md_text += "\n" + PAPER_CAVEATS
    (out_dir / "accuracy_by_sensor_pct.md").write_text(md_text)

    csv = [",".join(cols)]
    for r in rows:
        csv.append(",".join(cell(v) for v in r))
    (out_dir / "accuracy_by_sensor_pct.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(md))
    return rows


# ── scatter panel (paper-style) ─────────────────────────────────────────────────

def scatter_panel(ax, pred_r, gt_r, m, lim=None):
    ax.scatter(pred_r, gt_r, s=2, c="0.45", alpha=0.30, linewidths=0, rasterized=True)
    if lim is None:                                        # per-panel auto (fallback)
        lim = float(max(np.percentile(pred_r, 99.5), np.percentile(gt_r, 99.5), 1.0))
    ax.plot([0, lim], [0, lim], "k--", lw=1.0)             # 1:1 line
    a, b = np.polyfit(pred_r, gt_r, 1)                     # regression (GT on Pred)
    ax.plot([0, lim], [b, a * lim + b], "r-", lw=1.2)      # regression line
    # identical x/y scale: same numeric limits AND equal visual aspect, so the 1:1 line
    # sits at 45deg and "largest x == largest y" holds both in units and on screen.
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Prediction"); ax.set_ylabel("Ground Truth")
    txt = (f"N={m['N']}\n$R^2$={m['R2']:.3f}\nBias={m['Bias']:.3f}\n"
           f"MAE={m['MAE']:.3f}\nRMSE={m['RMSE']:.3f}\nNRMSE={m['NRMSE']:.3f}")
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.85))


# ── figure 6 (one frame, rows = sensor%) ────────────────────────────────────────

def figure6(results, frame_t, dates, out_dir, r2="det"):
    meta = results["meta"]; H, W = meta["grid"]; grid = H * W
    orry = results.get("mask_style") == "orry"
    rec = results["frames"][frame_t]
    avail = rec["avail_idx"]
    inh = inherent_miss(rec, grid)
    truth_r = radiance(rec["truth"], meta)                 # (n_avail,)
    vmax = float(np.percentile(truth_r, 99))
    pcts = sorted(results["sensor_pcts"])
    date = dates[frame_t]

    # pre-pass: gather each row's query prediction/truth and derive a SINGLE shared
    # scatter axis limit, so every metrics panel in the figure uses the identical x==y
    # scale (comparable row-to-row, and square via set_aspect in scatter_panel).
    rows = []
    scat_lim = 1.0
    for pct in pcts:
        run = get_run(rec, pct, 0)
        is_s = run["is_sensor"]; q = ~is_s
        pred_full_r = radiance(run["pred"], meta)          # (H*W,) full-grid radiance
        pred_q = pred_full_r[avail[q]]; gt_q = truth_r[q]
        rows.append((pct, run, is_s, q, pred_full_r, pred_q, gt_q))
        scat_lim = max(scat_lim, float(np.percentile(pred_q, 99.5)),
                       float(np.percentile(gt_q, 99.5)))

    fig, axes = plt.subplots(len(pcts), 3, figsize=(11, 3.5 * len(pcts)))
    axes = np.atleast_2d(axes)
    im_handle = None
    for i, (pct, run, is_s, q, pred_full_r, pred_q, gt_q) in enumerate(rows):
        sensor_flat = avail[is_s]
        # total missingness of the whole grid = everything NOT observed as a sensor
        # (inherent cloud gaps + the artificially held-out query pixels).
        tot_miss = 1.0 - int(is_s.sum()) / grid

        # (a) masked input: truth at sensors, blank at queries + inherently-missing
        va = np.full(avail.size, np.nan, np.float32); va[is_s] = truth_r[is_s]
        axes[i, 0].imshow(to_grid(avail, va, H, W), vmin=0, vmax=vmax, cmap=CMAP)
        # (b) FULL-FIELD reconstruction: model prediction over the whole grid (fills the
        # cloud gaps too), with observed sensor pixels overlaid as truth.
        recon = pred_full_r.copy(); recon[sensor_flat] = truth_r[is_s]
        im_handle = axes[i, 1].imshow(recon.reshape(H, W), vmin=0, vmax=vmax, cmap=CMAP)
        for j in (0, 1):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        # (c) scatter over held-out AVAILABLE (query) pixels, where truth exists;
        # shared scat_lim => same x/y scale across all rows.
        scatter_panel(axes[i, 2], pred_q, gt_q,
                      compute_metrics(pred_q, gt_q, r2=r2), lim=scat_lim)
        row = (f"{pct}% missing\n({tot_miss*100:.0f}% grid missing)" if orry
               else f"{pct}% sensors\n({tot_miss*100:.0f}% grid missing)")
        axes[i, 0].set_ylabel(row, fontsize=11)

    axes[0, 0].set_title("(a) Masked input")
    axes[0, 1].set_title("(b) Senseiver full-field reconstruction")
    axes[0, 2].set_title("(c) Evaluation")
    fig.suptitle(f"Columbus NTL — {date}   (inherent cloud mask: {inh*100:.0f}% of grid)",
                 y=1.0, fontsize=13)
    fig.colorbar(im_handle, ax=axes[:, :2].ravel().tolist(), shrink=0.6,
                 label="radiance", pad=0.01)
    out = out_dir / f"sensor_density_sweep_{date}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[report] wrote {out}  (inherent mask {inh*100:.0f}%)")


# ── figure 7 (scenes x methods) ─────────────────────────────────────────────────

def figure7(runs, frames, dates, ref_pct, out_dir):
    primary = next(iter(runs.values()))
    meta = primary["meta"]; H, W = meta["grid"]; grid = H * W
    labels = list(runs.keys())
    ncols = 2 + len(labels)                                # GT, gap, + one per method

    fig, axes = plt.subplots(len(frames), ncols, figsize=(3.2 * ncols, 3.4 * len(frames)))
    axes = np.atleast_2d(axes)
    for i, t in enumerate(frames):
        rec = primary["frames"][t]
        avail = rec["avail_idx"]
        inh = inherent_miss(rec, grid)
        truth_r = radiance(rec["truth"], meta)
        vmax = float(np.percentile(truth_r, 99))
        run0 = get_run(rec, ref_pct, 0)
        is_s = run0["is_sensor"]
        gap_miss = 1.0 - int(is_s.sum()) / grid           # inherent + artificial gap

        # Ground truth (all available; inherent cloud gaps stay white)
        axes[i, 0].imshow(to_grid(avail, truth_r, H, W), vmin=0, vmax=vmax, cmap=CMAP)
        # Artificial gap: only the sensors are shown (what each model sees)
        vgap = np.full(avail.size, np.nan, np.float32); vgap[is_s] = truth_r[is_s]
        axes[i, 1].imshow(to_grid(avail, vgap, H, W), vmin=0, vmax=vmax, cmap=CMAP)
        axes[i, 1].set_xlabel(f"{gap_miss*100:.0f}% grid missing", fontsize=9)
        # one FULL-FIELD reconstruction column per method (fills queries + cloud gaps)
        im_handle = None
        for j, label in enumerate(labels):
            r = get_run(runs[label]["frames"][t], ref_pct, 0)
            recon = radiance(r["pred"], meta).copy()
            recon[avail[r["is_sensor"]]] = truth_r[r["is_sensor"]]   # keep observed
            im_handle = axes[i, 2 + j].imshow(recon.reshape(H, W),
                                              vmin=0, vmax=vmax, cmap=CMAP)
        for j in range(ncols):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(f"{dates[t]}\ncloud mask {inh*100:.0f}%", fontsize=10)
        fig.colorbar(im_handle, ax=axes[i, :].tolist(), shrink=0.8, label="radiance", pad=0.01)

    gap_lbl = (f"Artificial gap ({ref_pct}% missing)" if primary.get("mask_style") == "orry"
               else f"Artificial gap ({ref_pct}% sensors)")
    titles = ["Ground truth", gap_lbl] + [f"{l} recon" for l in labels]
    for j, tt in enumerate(titles):
        axes[0, j].set_title(tt, fontsize=11)
    out = out_dir / "fullfield_reconstruction_by_model.png"
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[report] wrote {out}")


# ── main ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="label=dir entries (dir holds eval_runs.pkl)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_scenes", type=int, default=4, help="scenes in fig7")
    ap.add_argument("--scene_select", choices=["spread", "masked", "clear"],
                    default="spread",
                    help="fig7 scene pick: spread across missingness / most-masked / clearest")
    ap.add_argument("--scenes", default=None,
                    help="explicit comma-separated YYYY-MM-DD dates for fig7 (overrides select)")
    ap.add_argument("--fig6_date", default=None,
                    help="date for fig6 (default: a masked, median-missingness day)")
    ap.add_argument("--fig7_pct", type=int, default=None,
                    help="reference sensor%% for fig7 (default: lowest = hardest)")
    ap.add_argument("--r2", choices=["det", "pearson"], default="det",
                    help="R2 flavour: det = coefficient of determination (ours); pearson = "
                         "squared Pearson correlation (matches the Orry paper)")
    ap.add_argument("--paper_ref", choices=["none", "columbus", "columbus_table1"],
                    default="none",
                    help="append paper reference rows: 'columbus' = Fig-6 CMViT missingness "
                         "sweep (all masked-valid pixels); 'columbus_table1' = Table-1/Fig-8 "
                         "CMViT/CRYSTAL/NASA for the 2024-08-17 scene (3-method intersection)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs)
    dates = columbus_data.frame_dates()

    # frames common to all methods (so recon columns align across models)
    common = set.intersection(*[set(r["frames"].keys()) for r in runs.values()])
    primary = next(iter(runs.values()))
    grid = grid_size(primary)
    if not common:
        raise SystemExit("No common frames across the provided runs.")

    # Orry mask => the sweep axis is total missingness, not sensor fraction
    orry = primary.get("mask_style") == "orry"
    level_col = "missing%" if orry else "sensor%"

    # metrics table (all methods)
    build_table(runs, out_dir, r2=args.r2,
                paper_ref=(None if args.paper_ref == "none" else args.paper_ref),
                level_col=level_col)

    # fig6: one frame. Default = a masked (median-missingness) day so gaps are visible;
    # for the Orry comparison a CLEAR day makes the missingness target exact.
    if args.fig6_date:
        sel = select_frames(primary, dates, grid, "clear", 1, [args.fig6_date], allowed=common)
        frame6 = sel[0]
    elif orry:
        frame6 = select_frames(primary, dates, grid, "clear", 1, None, allowed=common)[0]
    else:
        spread = select_frames(primary, dates, grid, "spread", 10 ** 9, None, allowed=common)
        frame6 = spread[len(spread) // 2]                 # median inherent missingness
    figure6(primary, frame6, dates, out_dir, r2=args.r2)

    # fig7: scenes x methods (default spread across inherent missingness -> shows masks)
    ref_pct = args.fig7_pct if args.fig7_pct is not None else min(primary["sensor_pcts"])
    explicit = args.scenes.split(",") if args.scenes else None
    scenes = select_frames(primary, dates, grid, args.scene_select, args.n_scenes,
                           explicit, allowed=common)
    figure7(runs, scenes, dates, ref_pct, out_dir)


if __name__ == "__main__":
    main()
