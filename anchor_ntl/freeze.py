"""Writes PROTOCOL_FREEZE.md. Every hash and constant is read from disk here; the prose is
the protocol. Re-running after any change to a hashed file shows up as a hash diff in git.

    python -m anchor_ntl.freeze
"""
from __future__ import annotations

import hashlib
import json
from datetime import date

from anchor_ntl.config import FROZEN, MODEL_NAME, PROJ, RESULTS, load_global
from anchor_ntl.masks import bank as B


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    g = load_global()
    man = json.loads((FROZEN / "MANIFEST.json").read_text())
    cs = json.loads((FROZEN / "city_stats.json").read_text())
    se = json.loads((FROZEN / "strata_edges.json").read_text())
    mt = json.loads((RESULTS / "metrics_unit_test_banked_t0.json").read_text())
    code = ["anchor_ntl/eval/metrics.py", "anchor_ntl/eval/strata.py", "anchor_ntl/masks/bank.py",
            "anchor_ntl/data/h5tiles.py", "anchor_ntl/data/extract_qf.py",
            "anchor_ntl/data/city_stats.py", "anchor_ntl/eval/strata_edges.py",
            "anchor_ntl/methods/cmvit_released.py", "anchor_ntl/splits.py",
            "anchor_ntl/priors/strict_bank.py", "anchor_ntl/masks/track_a.py"]
    data = sorted((PROJ / "data_products").glob("qf_*"))
    L = [f"# PROTOCOL_FREEZE — {MODEL_NAME} benchmark (anchor-ntl)", "",
         # paper release note (2026-12-06): keep it when this file is regenerated
         "> **Note (2026-12-06, paper release).** This protocol (data, splits, frozen masks, metrics, information rule) is the one the paper uses. The model it names \"ANCHOR\" is the earlier ANCHOR-B01 (`anchor_ntl/model/`). The paper's ANCHOR is the 33,843-parameter model in `ANCHOR_improved/` (README.md, docs/ARCHITECTURE.md), scored with this protocol's code.", "",
         f"_Generated {date.today().isoformat()} (v3: per-city windows, track A, ANCHOR = retrieval dual encoder) by `python -m anchor_ntl.freeze`. Status: "
         "**PROVISIONAL — awaiting user review.** Items marked OPEN must be decided before the "
         "first test-set evaluation; any later change is a logged amendment with a reason. "
         "No method has been evaluated on the frozen test sets._", ""]

    L += ["## 1. Data", "",
          "* Product: NASA Black Marble **VNP46A2 Collection 1 (VersionID 001)**, pinned. The "
          "per-city GeoTIFFs are bit-identical to the C1 HDF5 tiles (DATA_INVENTORY.md); C2 "
          "tiles on disk are ignored.",
          f"* Cities (grid 224 × 224, 15″, EPSG:4326): {', '.join(B.CITIES)}.",
          f"* Window 2012-01-19 .. 2025-01-31. Excluded dates: {', '.join(sorted(B.EXCLUDE))} "
          "(Suomi NPP anomaly), plus any date without a C1 tile.",
          "* QF layers (cloud mask, snow, lunar irradiance) are read from the raw C1 HDF5 tiles; "
          "radiance from the GeoTIFFs (identical) or tiles.",
          "* Extracted products (sha256):", ""]
    L += [f"  * `data_products/{p.name}` `{sha(p)[:16]}…`" for p in data]
    L.append("")

    L += ["## 2. Clear definition, splits, mask bank", "",
          "* **Strict clear** = QF cloud confidence 'confident clear' AND cirrus bit 0 AND MQF ∈ "
          "{0, 1} (C1 high quality) AND radiance not fill. In C1 the first two are already implied "
          "by a finite radiance; the operative filter is **MQF ≠ 2**, which removes 3.2–8.2 % of "
          "the 'available' pixels the legacy harness used as truth. QF cloud-mask-quality bits are "
          "NOT part of the definition (they rate 57–71 % of Phoenix/Cairo pixels below 'high'); "
          "they are kept as a stratum.",
          "* **Per-city windows** (`anchor_ntl/splits.py`, 2026-10-14): each city's TEST window "
          "starts the day after the released CMViT checkpoint's training cut-off (Columbus "
          "2024-03-12, Phoenix 2024-01-15, Paris 2024-01-19, Xi'an 2024-01-03; Cairo and DFW "
          "2024-03-12) and ends 2025-01-31; our models are shifted back one year (train ≤ test "
          "start − 1 y − 1 d, val = the following year), exactly the cmvit_pub split for "
          "Columbus. Mask sources are split by the SOURCE city's windows. Learned models train "
          "on train dates with train-split masks only; checkpoints are selected on val.",
          f"* **Source pool**: every in-window date with strict-clear fraction ≥ {B.SOURCE_MIN_VISIBLE}; "
          "its mask = NOT strict clear. Index: `frozen/mask_bank/mask_bank_index.csv`.",
          f"* **Anchors** (dates reconstructed in val/test): strict-clear fraction ≥ {B.ANCHOR_MIN_VALID}.",
          "* **Instance** = anchor × transplanted mask. Observed (model input) = anchor strict-clear "
          "∧ ¬mask. **Evaluation pixels = anchor strict-clear ∧ mask** (never visible to any method). "
          "Missingness = 1 − |observed| / 50,176.",
          f"* **Per anchor**: {B.N_CURVE} real_curve (one per 5-pt bin, 17 bins over "
          f"{B.MISS_LO:.0%}–{B.MISS_HI:.0%}, rotated across anchors), {B.N_NATURAL} real_natural "
          f"(uniform from the split's own-city pool = the empirical cloud-fraction distribution, "
          f"truncated to {B.MISS_LO:.0%}–{B.MISS_HI:.0%}), {B.N_XCITY} real_xcity (other cities' "
          f"same-split pools), {B.N_SYNTH_NOISE} synth_noise (CMViT-style uniform noise, 11 × 11 "
          f"box filter, 2 × 2 patches) + {B.N_SYNTH_BOX} synth_box (random rectangles 8–64 px), the "
          "synthetic ones matched to the missingness of real_natural 0–4. ≥ "
          f"{B.MIN_EVAL_PX} eval px per instance. Base seed {man['base_seed']}.",
          "* A source date is never its own anchor's mask; masks never cross splits "
          "(`tests/test_frozen_sets.py`, PASS).", ""]

    L += ["### Frozen evaluation sets", "",
          "| split/city | anchor dates | instances | first .. last anchor | source masks | "
          "curve nearest-bin fallbacks | median eval px |", "|---|---|---|---|---|---|---|"]
    for k, v in man["summary"].items():
        L.append(f"| {k} | {v['n_anchor_dates']} | {v['n_instances']} | {v['first_anchor']} .. "
                 f"{v['last_anchor']} | {v['n_source_masks']} | {v['curve_nearest_fallbacks']} | "
                 f"{v['median_n_eval']} |")
    L += ["", "The `cmvit_zeroshot_clean` / `cmvit_finetune_clean` columns are kept as an "
          "audit; with the per-city windows every test anchor is clean by construction.", "",
          f"* `frozen/MANIFEST.json` sha256 `{sha(FROZEN / 'MANIFEST.json')}`",
          "* per-file hashes (from the manifest):", ""]
    L += [f"  * `{k}` `{v[:16]}…`" for k, v in man["sha256"].items()]
    L.append("")

    ta = json.loads((FROZEN / "track_a" / "MANIFEST.json").read_text())
    L += ["## 2b. Track A — the CMViT paper's own protocol, all six cities", "",
          "Usable scene = ≤ 75 % NaN 2 × 2 patches AND complete shipped Last_30 (reproduces the "
          "published train + test totals exactly); same per-city windows; masks = CMViT's own "
          f"generator, 75 % of all patches, seeds {ta['seeds'][0]}–{ta['seeds'][1]} "
          f"({ta['n_masks']} per scene), stored packed; truth = finite radiance in masked patches "
          "(the paper's definition, NOT strict). Columbus equals fusion-prior-ablation-ntl's "
          "`cmvit_pub` dates and masks exactly (asserted). NRMSE_MU uses the paper's city means "
          "(CMViT ckpt args; Cairo by the p.16 rule). Track A answers 'does ANCHOR beat CMViT on "
          "CMViT's own terms in every city'; track B (the real-cloud bank above) is the new, "
          "harder protocol.", "",
          "| city | train | val | test scenes | test window | instances | paper µ |",
          "|---|---|---|---|---|---|---|"]
    for c in B.CITIES:
        v = ta["summary"][c]
        L.append(f"| {c} | {v['train']['n']} | {v['val']['n']} | {v['test']['n']} | "
                 f"{v['test']['first']} .. {v['test']['last']} | {v['n_test_instances']} | "
                 f"{ta['summary']['paper_city_mu'][c]:.4f} |")
    L += ["", f"`frozen/track_a/MANIFEST.json` sha256 `{sha(FROZEN / 'track_a' / 'MANIFEST.json')}`", ""]

    L += ["## 3. Information contract (every method, test day t)", "",
          "Observed radiance at the instance's observed pixels + the observed mask; the strict "
          "(< t) prior p30 and its statistics [p_std30, p_stale, d1, local_masked_frac]; pixel "
          "coordinates (+ lat/lon); date and city. Rows needing more (raw causal history: DINEOF, "
          "Gapfill; future dates: CRYSTAL-published, Hao Bi-LSTM) are labelled `≥ parity` or "
          "`oracle`. A residual-over-p30 form is allowed for every method whose structure admits "
          "it. The CMViT released checkpoint keeps its own inputs (radiance + Last_30_Clear_Average, "
          "its own normalisation; a subset of the contract).",
          "* **p30 — RESOLVED (2026-10-14): each model gets its own preprocessing, both strictly "
          "< t.** ANCHOR and every method that consumes the contract: mean of the last 30 FINITE "
          "observations strictly before t, recomputed per city from "
          "`<City>/<year>/DNB_BRDF-Corrected_NTL/` (`anchor_ntl/priors/strict_bank.py`, the "
          "Columbus bank reproduced bit-for-bit) — the definition the Columbus ANCHOR checkpoints "
          "were trained on. CMViT and the NASA-30 row: the shipped "
          "`<City>/<year>/Last_30_Clear_Average/` layer (CMViT's training input; ≈ the same mean, "
          "exact on 52–69 % of pixels, median |Δ| ≈ 0, `results/last30_audit.json`).", ""]

    L += ["## 4. Metrics (code-hashed)", "",
          "Point metrics on evaluation pixels, physical radiance, per instance: **R2_COD** "
          "(1 − SSE/SST; CMViT eq. 14) is the R² of every results table; R2_PEARSON (squared "
          "Pearson, the legacy harness 'R2') is computed and stored as a DIAGNOSTIC only "
          "(appendix), always named; RMSE; NRMSE_MU (RMSE / µ_city) and NRMSE_IQR; MAE; BIAS; log1p "
          "RMSE/MAE; TOP10/TOP1 relative error (GT-defined, descriptive). Full-tile (log1p): SSIM, "
          "3-scale MS-SSIM, Sobel-gradient RMSE, radial power-spectrum ratio. Coverage + declared "
          "p30 fallback for partial methods. Probabilistic: CRPS (Gaussian / ensemble), 90 % "
          "interval coverage. Temporal: day-to-day difference correlation, lag-1 autocorrelation "
          "error.", "",
          "Validation of the metric code against the banked T0 Columbus predictions (legacy "
          "176 × 30 protocol; `tests/test_metrics.py`): per-instance max |Δ| vs banked CSVs "
          f"≤ 1.4e-5; 5-seed R2_PEARSON {mt['R2_PEARSON_mean_of_medians']:.5f} ± "
          f"{mt['R2_PEARSON_sd']:.5f} (reference 0.85100 ± 0.00022); the same predictions give "
          f"**R2_COD {mt['R2_COD_mean_of_medians']:.5f} ± {mt['R2_COD_sd']:.5f}** — the two "
          "definitions differ by ~0.011 on T0 itself.", "",
          "| file | sha256 |", "|---|---|"]
    L += [f"| `{c}` | `{sha(PROJ / c)}` |" for c in code]
    L.append("")

    L += ["### City constants (each city's train window, strict-clear pixels, scenes < 80 % missing) — track B", "",
          "| city | µ (NRMSE_MU) | IQR | q10 … q90, q99 edges | legacy 'finite' µ | lunar tercile edges | dates with snow |",
          "|---|---|---|---|---|---|---|"]
    for c in B.CITIES:
        s = cs[c]
        L.append(f"| {c} | {s['mu']:.4f} | {s['iqr']:.2f} | "
                 f"{', '.join(f'{x:.1f}' for x in s['q_edges'])} | {s['mu_legacy_finite']:.4f} | "
                 f"{', '.join(f'{x:.2f}' for x in se[c]['lunar_tercile_edges'])} | "
                 f"{se[c]['share_dates_with_snow']:.3f} |")
    L += ["", "Track B uses these µ; track A uses the paper's µ (Columbus 7.007). The Columbus "
          "log1p+minmax normaliser of the existing checkpoints (lmax 8.2404) was fitted over "
          "2012–2024 (it saw test-year pixels); it is kept for zero-shot use of those "
          "checkpoints, and per-city training uses train-window-only constants. The lower lunar tercile edge is "
          "0.5 nW because a third or more of dates have the moon down; the strata read "
          "moon-down / low / high.", f"`frozen/city_stats.json` `{sha(FROZEN / 'city_stats.json')[:16]}…`, "
          f"`frozen/strata_edges.json` `{sha(FROZEN / 'strata_edges.json')[:16]}…`", ""]

    L += ["### Strata (all pre-prediction keys except the labelled GT slice)", "",
          "Prior staleness (days since last strict-clear obs before t: 0–1/2–3/4–7/8–14/>14); "
          "distance to nearest observed pixel (km, latitude-correct pixel size, 0.5-km bins, last "
          "bin ≥ 5 km); brightness = city decile of **p30** (primary) and of GT (descriptive "
          "only); lunar tercile; snow flag; season; realised missingness; source kind "
          "(real/synthetic/cross-city). GHSL built-up: **not built** (no GHSL raster on disk, "
          "`allow_download: false`).", ""]

    L += ["## 5. Methods and tiers", "",
          "| tier | row | status |", "|---|---|---|",
          f"| proposed | **{MODEL_NAME}** = retrieval dual-encoder Senseiver: attention fusion, per-query read of the 32 nearest visible pixels, log-space + 0.02 linear-z loss, 200 epochs, checkpoint = min validation loss (`configs/anchor.yaml`, `checkpoints/anchor/`, code `anchor_ntl/model/`; Columbus: R2_COD 0.8540 ± 0.0004 vs CMViT-924 0.8447 on cmvit_pub) | Columbus checkpoints in this repo (3 seeds); other cities: zero-shot (track A) first, then per-city training |",
          "| reference | ANCHOR-200 (the 2026-10-14 ANCHOR: dual encoder without retrieval, `fusion-prior-ablation-ntl/configs/p30_ep200__attention.yaml`; R2_COD 0.8445 ± 0.0005) | ablation row |",
          "| reference | T0 (average fusion, 120 epochs, val-R² checkpoint; the previous ANCHOR) | code-path regression PASS (README_RUNLOG.md); not a results row |",
          f"| proposed variant | {MODEL_NAME} + season × p30-quartile smearing correction (fit on train/val) | Phase 4 |",
          "| resolved | per-query retrieval | part of ANCHOR since 2026-10-19 (config `include_retrieval_row: RESOLVED`) |",
          "| must-have | **NASA (paper's definition)** = shipped Last_30_Clear_Average (mean of the 30 most recent clear observations) | Phase 3 |",
          "| must-have | Prior alone = ANCHOR's recomputed strict p30, no network | Phase 3 |",
          "| labelled | NASA operational product as shipped (`Gap_Filled_DNB_BRDF-Corrected_NTL`) — 'operational product', not 'NASA' | Phase 3 |",
          "| dropped | 'NASA last clear observation' recomputed row (superseded: the paper's NASA is the 30-observation mean) | — |",
          "| must-have | CRYSTAL causal; CRYSTAL published (oracle) | Phase 3 |",
          "| must-have | Hao et al. 2023 causal (oracle Bi-LSTM optional) | Phase 4 |",
          "| **must-have (main CMViT row)** | **CMViT (published checkpoint-924)** — their weights, model code and preprocessing, x2 = shipped Last_30, no retraining; zero-shot in non-Columbus cities (Table 4) | Phase 3; dates resolved by the per-city windows |",
          "| sensitivity | CMViT checkpoint-4999 (end of schedule); city fine-tunes (Paris/Phoenix/Xi'an epoch 999, unpublished; DFW not used — diverged) | Phase 3 |",
          "| **deferred, optional** | CMViT retrained under the new mask bank | **not part of this run**; future row |",
          "| must-have | observation-only Perceiver-IO baseline (Senseiver-style) | Phase 4 |",
          "| must-have | residual IDW, residual kriging/KED | Phase 3 |",
          "| must-have | Gappy POD (train-year EOFs); DINEOF (≥ parity) | Phase 3 |",
          "| recommended | Gapfill, past-only (≥ parity) | Phase 3 |",
          "| must-have | mask + prior partial-conv U-Net (+ p30-residual variant) | Phase 4 |",
          "| must-have | neural process (TNP-D or ConvCNP) | Phase 4 |",
          "| must-have | LightGBM on RFSI features (residual target) | Phase 3 |",
          "| recommended | causal harmonic regression | Phase 3 |",
          "| optional | HDNTL-style 3×3 IDW + past-5-day; LaMa-FFC; conditional DDPM | Phase 3/4 if budget |",
          "| cite only | Xu 2026 GNN; STARS; SFAC; STCIM/SCIM | — |", ""]

    L += ["## 6. Headline and analysis plan", "",
          "* **Headline metric:** R2_COD. Track A (paper protocol) per city vs CMViT-924; track "
          "B on **real_natural** masks, test split, per-city and joint regimes (LOCO reported in "
          "full). R2_PEARSON only in the appendix. Secondary: "
          "RMSE (nW cm⁻² sr⁻¹), MAE, BIAS — NRMSE is NOT reported (user, 2026-10-14); a CMViT "
          "number published as NRMSE is converted to RMSE = NRMSE × the paper's city µ; missingness curves from real_curve; synthetic-vs-real ranking "
          "agreement (Kendall τ) from synth_* vs real_natural.",
          "* **Unit of analysis = test anchor date** (average masks within a date; average seeds "
          "before between-method tests; seed mean ± sd reported separately). Per city × metric, "
          f"{MODEL_NAME} vs each baseline: median paired difference, 95 % moving-block bootstrap CI "
          "(7-day blocks, 10,000 resamples), Wilcoxon signed-rank, Holm across (baseline × city × "
          "metric), Cliff's δ, win rate with bootstrap CI. Friedman + CD diagram as a visual only. "
          "Stratified metrics with CIs; joint regression of per-pixel |error| on all strata.",
          f"* Seeds: {g['seeds']} for learned models in primary regimes; "
          f"{g['loco_seeds_expensive']} for expensive models in LOCO.", ""]

    L += ["## 7. Defaults chosen in this run (each is a logged decision)", "",
          "1. Collection 1 pinned (the only collection on disk for 4 of 6 cities' tiles).",
          "2. 'Top quality' read as MQF high quality, not QF cloud-mask-quality = high.",
          "3. Anchor threshold 0.90 strict-clear (test anchors: 43 Paris … 192 Cairo).",
          "4. Per-anchor mask mix 10 curve + 10 natural + 5 cross-city + 5 + 5 synthetic.",
          "5. Natural distribution truncated to realised missingness 10–95 % (fully overcast "
          "nights would leave nothing observed; prior-only behaviour there is a separate stratum).",
          "6. Source masks need ≥ 5 % of their own grid clear.",
          "7. μ, IQR, quantile edges, lunar edges from each city's train window only.",
          "8. Synthetic CMViT-style masks use the released code's parameters (uniform noise, "
          "11 × 11 box, 2 × 2 patches) at the pixel level.",
          "9. Cross-city masks need no resampling (all grids are 224 × 224 at 15″).",
          "10. MS-SSIM uses 3 scales (224 px tiles), weights renormalised.",
          "11. Cairo and DFW test windows start 2024-03-12 (no usable CMViT cut-off).", ""]

    L += ["## 7b. Resolved by the user (2026-10-14)", "",
          f"* {MODEL_NAME} = attention fusion, 200 epochs (min-val-loss checkpoint). Superseded "
          "2026-10-19: ANCHOR = the retrieval dual encoder (§5); the earlier model is ANCHOR-200.",
          "* CMViT = published checkpoint-924; per-city test windows after each cut-off.",
          "* Two tracks: A = paper protocol (finite truth), B = real-cloud bank (strict truth).",
          "* p30: own preprocessing per model (see §3). NASA = 30-observation mean (shipped "
          "Last_30); Gap_Filled labelled as the operational product.",
          "* R2_COD headline; Pearson diagnostic only.", ""]

    pa = man["summary"]["test/paris"]["n_anchor_dates"]
    L += ["## 8. OPEN — needs the user before the first test evaluation", "",
          f"1. Track B Paris has {pa} test anchors at the 0.90 strict-clear threshold; keep, or "
          "lower to 0.80.",
          "2. Zero-shot normalisation for CMViT in non-Columbus cities (Columbus vs city-specific "
          "mean/std) — settled empirically by whichever reproduces the manuscript's Table 4.", ""]
    (PROJ / "PROTOCOL_FREEZE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
