# PROTOCOL_FREEZE — ANCHOR benchmark (anchor-ntl)

> **Note (2026-12-06, paper release).** This protocol (data, splits, frozen masks, metrics, information rule) is the one the paper uses. The model it names "ANCHOR" is the earlier ANCHOR-B01 (`anchor_ntl/model/`). The paper's ANCHOR is the 33,843-parameter model in `ANCHOR_improved/` (README.md, docs/ARCHITECTURE.md), scored with this protocol's code.

_Generated 2026-10-26 (v3: per-city windows, track A, ANCHOR = retrieval dual encoder) by `python -m anchor_ntl.freeze`. Status: **PROVISIONAL — awaiting user review.** Items marked OPEN must be decided before the first test-set evaluation; any later change is a logged amendment with a reason. No method has been evaluated on the frozen test sets._

## 1. Data

* Product: NASA Black Marble **VNP46A2 Collection 1 (VersionID 001)**, pinned. The per-city GeoTIFFs are bit-identical to the C1 HDF5 tiles (DATA_INVENTORY.md); C2 tiles on disk are ignored.
* Cities (grid 224 × 224, 15″, EPSG:4326): columbus, phoenix, dfw, cairo, paris, xian.
* Window 2012-01-19 .. 2025-01-31. Excluded dates: 2024-07-24 (Suomi NPP anomaly), plus any date without a C1 tile.
* QF layers (cloud mask, snow, lunar irradiance) are read from the raw C1 HDF5 tiles; radiance from the GeoTIFFs (identical) or tiles.
* Extracted products (sha256):

  * `data_products/qf_cairo.npz` `fb213291b78740b8…`
  * `data_products/qf_cairo_dates.csv` `1c15b8c7d8a704ad…`
  * `data_products/qf_columbus.npz` `41e5cea67d619ad7…`
  * `data_products/qf_columbus_dates.csv` `d74fbd70fcbc9eb1…`
  * `data_products/qf_dfw.npz` `9afb340f7afaeefb…`
  * `data_products/qf_dfw_dates.csv` `f6362b8205fa8e38…`
  * `data_products/qf_paris.npz` `29044c239e6dff7f…`
  * `data_products/qf_paris_dates.csv` `da35e2a6de432e83…`
  * `data_products/qf_phoenix.npz` `76bf4416977fb692…`
  * `data_products/qf_phoenix_dates.csv` `7bc3446e1a76bd8d…`
  * `data_products/qf_xian.npz` `5e155cfc984f85c1…`
  * `data_products/qf_xian_dates.csv` `000d9594a28099f9…`

## 2. Clear definition, splits, mask bank

* **Strict clear** = QF cloud confidence 'confident clear' AND cirrus bit 0 AND MQF ∈ {0, 1} (C1 high quality) AND radiance not fill. In C1 the first two are already implied by a finite radiance; the operative filter is **MQF ≠ 2**, which removes 3.2–8.2 % of the 'available' pixels the legacy harness used as truth. QF cloud-mask-quality bits are NOT part of the definition (they rate 57–71 % of Phoenix/Cairo pixels below 'high'); they are kept as a stratum.
* **Per-city windows** (`anchor_ntl/splits.py`, 2026-10-14): each city's TEST window starts the day after the released CMViT checkpoint's training cut-off (Columbus 2024-03-12, Phoenix 2024-01-15, Paris 2024-01-19, Xi'an 2024-01-03; Cairo and DFW 2024-03-12) and ends 2025-01-31; our models are shifted back one year (train ≤ test start − 1 y − 1 d, val = the following year), exactly the cmvit_pub split for Columbus. Mask sources are split by the SOURCE city's windows. Learned models train on train dates with train-split masks only; checkpoints are selected on val.
* **Source pool**: every in-window date with strict-clear fraction ≥ 0.05; its mask = NOT strict clear. Index: `frozen/mask_bank/mask_bank_index.csv`.
* **Anchors** (dates reconstructed in val/test): strict-clear fraction ≥ 0.9.
* **Instance** = anchor × transplanted mask. Observed (model input) = anchor strict-clear ∧ ¬mask. **Evaluation pixels = anchor strict-clear ∧ mask** (never visible to any method). Missingness = 1 − |observed| / 50,176.
* **Per anchor**: 10 real_curve (one per 5-pt bin, 17 bins over 10%–95%, rotated across anchors), 10 real_natural (uniform from the split's own-city pool = the empirical cloud-fraction distribution, truncated to 10%–95%), 5 real_xcity (other cities' same-split pools), 5 synth_noise (CMViT-style uniform noise, 11 × 11 box filter, 2 × 2 patches) + 5 synth_box (random rectangles 8–64 px), the synthetic ones matched to the missingness of real_natural 0–4. ≥ 200 eval px per instance. Base seed 20261012.
* A source date is never its own anchor's mask; masks never cross splits (`tests/test_frozen_sets.py`, PASS).

### Frozen evaluation sets

| split/city | anchor dates | instances | first .. last anchor | source masks | curve nearest-bin fallbacks | median eval px |
|---|---|---|---|---|---|---|
| val/columbus | 91 | 3185 | 2023-03-15 .. 2024-03-11 | 248 | 0 | 26707 |
| val/phoenix | 157 | 5495 | 2023-01-19 .. 2024-01-13 | 325 | 0 | 19074 |
| val/dfw | 129 | 4515 | 2023-03-25 .. 2024-03-10 | 273 | 0 | 24092 |
| val/cairo | 195 | 6825 | 2023-03-12 .. 2024-03-10 | 343 | 2 | 14001 |
| val/paris | 56 | 1960 | 2023-01-31 .. 2024-01-16 | 209 | 0 | 24557 |
| val/xian | 101 | 3535 | 2023-01-08 .. 2024-01-02 | 248 | 0 | 23285 |
| test/columbus | 81 | 2835 | 2024-03-12 .. 2025-01-30 | 209 | 1 | 22907 |
| test/phoenix | 144 | 5040 | 2024-01-15 .. 2025-01-31 | 316 | 0 | 16344 |
| test/dfw | 122 | 4270 | 2024-03-12 .. 2025-01-31 | 247 | 2 | 22327 |
| test/cairo | 154 | 5390 | 2024-03-12 .. 2025-01-31 | 284 | 83 | 11384 |
| test/paris | 41 | 1435 | 2024-01-19 .. 2025-01-31 | 188 | 0 | 26772 |
| test/xian | 97 | 3395 | 2024-01-03 .. 2025-01-29 | 244 | 0 | 23692 |

The `cmvit_zeroshot_clean` / `cmvit_finetune_clean` columns are kept as an audit; with the per-city windows every test anchor is clean by construction.

* `frozen/MANIFEST.json` sha256 `8dbcc019d1f40ded9b236be6f3de09c009466a15fb19c1acf6fce74612e77769`
* per-file hashes (from the manifest):

  * `city_stats.json` `863c98b911c1c56c…`
  * `evalset_test_cairo.csv` `2692d9c543854dbf…`
  * `evalset_test_cairo.npz` `ae6313b3e02b639f…`
  * `evalset_test_columbus.csv` `e5e34f24d3bbb894…`
  * `evalset_test_columbus.npz` `6ff423981f3a763a…`
  * `evalset_test_dfw.csv` `c23011df835acda6…`
  * `evalset_test_dfw.npz` `84ad9fc7405ae602…`
  * `evalset_test_paris.csv` `ae56fbbe449f3897…`
  * `evalset_test_paris.npz` `97d9d1942b101642…`
  * `evalset_test_phoenix.csv` `4b44a30bb9e22d07…`
  * `evalset_test_phoenix.npz` `074706971d8cde97…`
  * `evalset_test_xian.csv` `9f0b91c985be0ee1…`
  * `evalset_test_xian.npz` `46af34976e904add…`
  * `evalset_val_cairo.csv` `565339f0dcbdae60…`
  * `evalset_val_cairo.npz` `878b7852c8f32b33…`
  * `evalset_val_columbus.csv` `d33e0925e572bb8c…`
  * `evalset_val_columbus.npz` `b29499ecac14c089…`
  * `evalset_val_dfw.csv` `aac6d61c2afc46bf…`
  * `evalset_val_dfw.npz` `5e6aca3450972fa1…`
  * `evalset_val_paris.csv` `907f350dd2fee6c1…`
  * `evalset_val_paris.npz` `e5731296c36d4e9e…`
  * `evalset_val_phoenix.csv` `42b88fc1d60eca6e…`
  * `evalset_val_phoenix.npz` `be06d106a398d85c…`
  * `evalset_val_xian.csv` `619b555fe4c4e268…`
  * `evalset_val_xian.npz` `6d33d36a210e8e27…`
  * `mask_bank/cairo_source_masks.npz` `afaf4e71c8a1135b…`
  * `mask_bank/columbus_source_masks.npz` `d9d0fe5f073e3d5b…`
  * `mask_bank/dfw_source_masks.npz` `d74cfc32be4be342…`
  * `mask_bank/mask_bank_index.csv` `3208586ad92ecc4b…`
  * `mask_bank/paris_source_masks.npz` `62b5332e4d2138c1…`
  * `mask_bank/phoenix_source_masks.npz` `79866f121e7ea99b…`
  * `mask_bank/xian_source_masks.npz` `7d9e64a88a355e9f…`
  * `strata_edges.json` `1668e846e1c3282c…`
  * `track_a/masks_test_columbus.npz` `43cb56009209d90b…`
  * `track_a/split_columbus.json` `76b50374d969e7ee…`

## 2b. Track A — the CMViT paper's own protocol, all six cities

Usable scene = ≤ 75 % NaN 2 × 2 patches AND complete shipped Last_30 (reproduces the published train + test totals exactly); same per-city windows; masks = CMViT's own generator, 75 % of all patches, seeds 33–82 (50 per scene), stored packed; truth = finite radiance in masked patches (the paper's definition, NOT strict). Columbus equals fusion-prior-ablation-ntl's `cmvit_pub` dates and masks exactly (asserted). NRMSE_MU uses the paper's city means (CMViT ckpt args; Cairo by the p.16 rule). Track A answers 'does ANCHOR beat CMViT on CMViT's own terms in every city'; track B (the real-cloud bank above) is the new, harder protocol.

| city | train | val | test scenes | test window | instances | paper µ |
|---|---|---|---|---|---|---|
| columbus | 1984 | 192 | 171 | 2024-03-12 .. 2025-01-30 | 8550 | 7.0067 |
| phoenix | 2780 | 292 | 283 | 2024-01-15 .. 2025-01-31 | 14150 | 13.3627 |
| dfw | 2277 | 234 | 210 | 2024-03-12 .. 2025-01-31 | 10500 | 24.2038 |
| cairo | 2467 | 330 | 268 | 2024-03-12 .. 2025-01-31 | 13400 | 19.8430 |
| paris | 1633 | 159 | 135 | 2024-01-19 .. 2025-01-31 | 6750 | 14.2132 |
| xian | 1935 | 209 | 205 | 2024-01-03 .. 2025-01-29 | 10250 | 6.7270 |

`frozen/track_a/MANIFEST.json` sha256 `ae490848dfa96156eacac75f9cf39330d9c327022f7d86055dfea767a0df758e`

## 3. Information contract (every method, test day t)

Observed radiance at the instance's observed pixels + the observed mask; the strict (< t) prior p30 and its statistics [p_std30, p_stale, d1, local_masked_frac]; pixel coordinates (+ lat/lon); date and city. Rows needing more (raw causal history: DINEOF, Gapfill; future dates: CRYSTAL-published, Hao Bi-LSTM) are labelled `≥ parity` or `oracle`. A residual-over-p30 form is allowed for every method whose structure admits it. The CMViT released checkpoint keeps its own inputs (radiance + Last_30_Clear_Average, its own normalisation; a subset of the contract).
* **p30 — RESOLVED (2026-10-14): each model gets its own preprocessing, both strictly < t.** ANCHOR and every method that consumes the contract: mean of the last 30 FINITE observations strictly before t, recomputed per city from `<City>/<year>/DNB_BRDF-Corrected_NTL/` (`anchor_ntl/priors/strict_bank.py`, the Columbus bank reproduced bit-for-bit) — the definition the Columbus ANCHOR checkpoints were trained on. CMViT and the NASA-30 row: the shipped `<City>/<year>/Last_30_Clear_Average/` layer (CMViT's training input; ≈ the same mean, exact on 52–69 % of pixels, median |Δ| ≈ 0, `results/last30_audit.json`).

## 4. Metrics (code-hashed)

Point metrics on evaluation pixels, physical radiance, per instance: **R2_COD** (1 − SSE/SST; CMViT eq. 14) is the R² of every results table; R2_PEARSON (squared Pearson, the legacy harness 'R2') is computed and stored as a DIAGNOSTIC only (appendix), always named; RMSE; NRMSE_MU (RMSE / µ_city) and NRMSE_IQR; MAE; BIAS; log1p RMSE/MAE; TOP10/TOP1 relative error (GT-defined, descriptive). Full-tile (log1p): SSIM, 3-scale MS-SSIM, Sobel-gradient RMSE, radial power-spectrum ratio. Coverage + declared p30 fallback for partial methods. Probabilistic: CRPS (Gaussian / ensemble), 90 % interval coverage. Temporal: day-to-day difference correlation, lag-1 autocorrelation error.

Validation of the metric code against the banked T0 Columbus predictions (legacy 176 × 30 protocol; `tests/test_metrics.py`): per-instance max |Δ| vs banked CSVs ≤ 1.4e-5; 5-seed R2_PEARSON 0.85100 ± 0.00022 (reference 0.85100 ± 0.00022); the same predictions give **R2_COD 0.83974 ± 0.00198** — the two definitions differ by ~0.011 on T0 itself.

| file | sha256 |
|---|---|
| `anchor_ntl/eval/metrics.py` | `45bf0b20bb560fe83f6ae479c10c94b2ea325c65d9d6f8a7b1105129a9109114` |
| `anchor_ntl/eval/strata.py` | `c0ce0c69015ea96deae788900b534da76cd053e2a44dae940f6dea575726dd9c` |
| `anchor_ntl/masks/bank.py` | `7bcad67414daf9a871b18446af27ff76e8e89feecf0de7da6b5862cc41fefb4c` |
| `anchor_ntl/data/h5tiles.py` | `ff1e262cdccd9d51ee54b9edba1999e8b9e364792e33ad3f2914dac98c54b7d8` |
| `anchor_ntl/data/extract_qf.py` | `c9770ed58e35ac071a993263b18b4219622ada9eccf54f00c1dd3071a5e880d2` |
| `anchor_ntl/data/city_stats.py` | `05bef0c22e63fa642cb0bbb980610fb9d880beba0536b18f5e658d4af5cb57c1` |
| `anchor_ntl/eval/strata_edges.py` | `f49d35900aa0f5aed58fb56ccd00c824d06e53565ae781aac63ab211c511c923` |
| `anchor_ntl/methods/cmvit_released.py` | `40dda2ef046243d140c39080e63d4f9124c08a4130232050d852ada4714b110d` |
| `anchor_ntl/splits.py` | `ecad5f636c2aa7893ec5c4529a0b735873ba4913f72ae090ab6ed9d17d1a64cd` |
| `anchor_ntl/priors/strict_bank.py` | `cba6afa266a4da9a3825bbc491ccb4e1b003694a352ab930e472aaeb21f427ce` |
| `anchor_ntl/masks/track_a.py` | `cf80b3101ff019cdfa99500a82d50e66ce41b51a17951760051e0fbdb47852ad` |

2026-12-07: the `cmvit_released.py` hash was updated from `fd13a5ec59a1d0a9d0c8e17a75ded595584a15ecfb72c1f7bd4e9f7fa5d14379` (the file as frozen) to `40dda2ef046243d140c39080e63d4f9124c08a4130232050d852ada4714b110d`. Commit d90581a (paper-v1) added a fallback that loads CMViT's byte-identical files from `third_party/cmvit/` when the workspace copy is absent; with the workspace present the file runs exactly as frozen.

### City constants (each city's train window, strict-clear pixels, scenes < 80 % missing) — track B

| city | µ (NRMSE_MU) | IQR | q10 … q90, q99 edges | legacy 'finite' µ | lunar tercile edges | dates with snow |
|---|---|---|---|---|---|---|
| columbus | 6.5638 | 2.40 | 0.4, 0.6, 0.7, 0.9, 1.1, 1.4, 2.2, 5.0, 18.7, 81.4 | 6.9077 | 0.50, 26.50 | 0.201 |
| phoenix | 12.8158 | 17.90 | 0.2, 0.4, 0.6, 0.8, 1.3, 3.5, 12.4, 24.1, 39.6, 101.1 | 13.0156 | 0.50, 27.70 | 0.016 |
| dfw | 23.6065 | 29.10 | 0.9, 1.6, 2.8, 5.4, 11.2, 18.4, 26.3, 37.7, 62.5, 156.0 | 23.4121 | 0.50, 27.60 | 0.046 |
| cairo | 20.1478 | 19.30 | 0.5, 1.0, 1.7, 3.3, 5.8, 9.7, 15.6, 28.4, 64.4, 157.7 | 19.8430 | 0.50, 27.70 | 0.014 |
| paris | 14.9810 | 18.10 | 0.6, 0.8, 1.2, 1.7, 2.9, 5.6, 12.8, 27.1, 48.7, 105.2 | 14.8343 | 0.50, 26.53 | 0.060 |
| xian | 6.0501 | 2.70 | 0.2, 0.4, 0.6, 0.8, 1.0, 1.4, 2.3, 4.9, 17.8, 68.6 | 6.2094 | 0.50, 26.70 | 0.091 |

Track B uses these µ; track A uses the paper's µ (Columbus 7.007). The Columbus log1p+minmax normaliser of the existing checkpoints (lmax 8.2404) was fitted over 2012–2024 (it saw test-year pixels); it is kept for zero-shot use of those checkpoints, and per-city training uses train-window-only constants. The lower lunar tercile edge is 0.5 nW because a third or more of dates have the moon down; the strata read moon-down / low / high.
`frozen/city_stats.json` `863c98b911c1c56c…`, `frozen/strata_edges.json` `1668e846e1c3282c…`

### Strata (all pre-prediction keys except the labelled GT slice)

Prior staleness (days since last strict-clear obs before t: 0–1/2–3/4–7/8–14/>14); distance to nearest observed pixel (km, latitude-correct pixel size, 0.5-km bins, last bin ≥ 5 km); brightness = city decile of **p30** (primary) and of GT (descriptive only); lunar tercile; snow flag; season; realised missingness; source kind (real/synthetic/cross-city). GHSL built-up: **not built** (no GHSL raster on disk, `allow_download: false`).

## 5. Methods and tiers

| tier | row | status |
|---|---|---|
| proposed | **ANCHOR** = retrieval dual-encoder Senseiver: attention fusion, per-query read of the 32 nearest visible pixels, log-space + 0.02 linear-z loss, 200 epochs, checkpoint = min validation loss (`configs/anchor.yaml`, `checkpoints/anchor/`, code `anchor_ntl/model/`; Columbus: R2_COD 0.8540 ± 0.0004 vs CMViT-924 0.8447 on cmvit_pub) | Columbus checkpoints in this repo (3 seeds); other cities: zero-shot (track A) first, then per-city training |
| reference | ANCHOR-200 (the 2026-10-14 ANCHOR: dual encoder without retrieval, `fusion-prior-ablation-ntl/configs/p30_ep200__attention.yaml`; R2_COD 0.8445 ± 0.0005) | ablation row |
| reference | T0 (average fusion, 120 epochs, val-R² checkpoint; the previous ANCHOR) | code-path regression PASS (README_RUNLOG.md); not a results row |
| proposed variant | ANCHOR + season × p30-quartile smearing correction (fit on train/val) | Phase 4 |
| resolved | per-query retrieval | part of ANCHOR since 2026-10-19 (config `include_retrieval_row: RESOLVED`) |
| must-have | **NASA (paper's definition)** = shipped Last_30_Clear_Average (mean of the 30 most recent clear observations) | Phase 3 |
| must-have | Prior alone = ANCHOR's recomputed strict p30, no network | Phase 3 |
| labelled | NASA operational product as shipped (`Gap_Filled_DNB_BRDF-Corrected_NTL`) — 'operational product', not 'NASA' | Phase 3 |
| dropped | 'NASA last clear observation' recomputed row (superseded: the paper's NASA is the 30-observation mean) | — |
| must-have | CRYSTAL causal; CRYSTAL published (oracle) | Phase 3 |
| must-have | Hao et al. 2023 causal (oracle Bi-LSTM optional) | Phase 4 |
| **must-have (main CMViT row)** | **CMViT (published checkpoint-924)** — their weights, model code and preprocessing, x2 = shipped Last_30, no retraining; zero-shot in non-Columbus cities (Table 4) | Phase 3; dates resolved by the per-city windows |
| sensitivity | CMViT checkpoint-4999 (end of schedule); city fine-tunes (Paris/Phoenix/Xi'an epoch 999, unpublished; DFW not used — diverged) | Phase 3 |
| **deferred, optional** | CMViT retrained under the new mask bank | **not part of this run**; future row |
| must-have | observation-only Perceiver-IO baseline (Senseiver-style) | Phase 4 |
| must-have | residual IDW, residual kriging/KED | Phase 3 |
| must-have | Gappy POD (train-year EOFs); DINEOF (≥ parity) | Phase 3 |
| recommended | Gapfill, past-only (≥ parity) | Phase 3 |
| must-have | mask + prior partial-conv U-Net (+ p30-residual variant) | Phase 4 |
| must-have | neural process (TNP-D or ConvCNP) | Phase 4 |
| must-have | LightGBM on RFSI features (residual target) | Phase 3 |
| recommended | causal harmonic regression | Phase 3 |
| optional | HDNTL-style 3×3 IDW + past-5-day; LaMa-FFC; conditional DDPM | Phase 3/4 if budget |
| cite only | Xu 2026 GNN; STARS; SFAC; STCIM/SCIM | — |

## 6. Headline and analysis plan

* **Headline metric:** R2_COD. Track A (paper protocol) per city vs CMViT-924; track B on **real_natural** masks, test split, per-city and joint regimes (LOCO reported in full). R2_PEARSON only in the appendix. Secondary: RMSE (nW cm⁻² sr⁻¹), MAE, BIAS — NRMSE is NOT reported (user, 2026-10-14); a CMViT number published as NRMSE is converted to RMSE = NRMSE × the paper's city µ; missingness curves from real_curve; synthetic-vs-real ranking agreement (Kendall τ) from synth_* vs real_natural.
* **Unit of analysis = test anchor date** (average masks within a date; average seeds before between-method tests; seed mean ± sd reported separately). Per city × metric, ANCHOR vs each baseline: median paired difference, 95 % moving-block bootstrap CI (7-day blocks, 10,000 resamples), Wilcoxon signed-rank, Holm across (baseline × city × metric), Cliff's δ, win rate with bootstrap CI. Friedman + CD diagram as a visual only. Stratified metrics with CIs; joint regression of per-pixel |error| on all strata.
* Seeds: [0, 1, 2, 3, 4] for learned models in primary regimes; [0, 1, 2] for expensive models in LOCO.

## 7. Defaults chosen in this run (each is a logged decision)

1. Collection 1 pinned (the only collection on disk for 4 of 6 cities' tiles).
2. 'Top quality' read as MQF high quality, not QF cloud-mask-quality = high.
3. Anchor threshold 0.90 strict-clear (test anchors: 43 Paris … 192 Cairo).
4. Per-anchor mask mix 10 curve + 10 natural + 5 cross-city + 5 + 5 synthetic.
5. Natural distribution truncated to realised missingness 10–95 % (fully overcast nights would leave nothing observed; prior-only behaviour there is a separate stratum).
6. Source masks need ≥ 5 % of their own grid clear.
7. μ, IQR, quantile edges, lunar edges from each city's train window only.
8. Synthetic CMViT-style masks use the released code's parameters (uniform noise, 11 × 11 box, 2 × 2 patches) at the pixel level.
9. Cross-city masks need no resampling (all grids are 224 × 224 at 15″).
10. MS-SSIM uses 3 scales (224 px tiles), weights renormalised.
11. Cairo and DFW test windows start 2024-03-12 (no usable CMViT cut-off).

## 7b. Resolved by the user (2026-10-14)

* ANCHOR = attention fusion, 200 epochs (min-val-loss checkpoint). Superseded 2026-10-19: ANCHOR = the retrieval dual encoder (§5); the earlier model is ANCHOR-200.
* CMViT = published checkpoint-924; per-city test windows after each cut-off.
* Two tracks: A = paper protocol (finite truth), B = real-cloud bank (strict truth).
* p30: own preprocessing per model (see §3). NASA = 30-observation mean (shipped Last_30); Gap_Filled labelled as the operational product.
* R2_COD headline; Pearson diagnostic only.

## 8. OPEN — needs the user before the first test evaluation

1. Track B Paris has 41 test anchors at the 0.90 strict-clear threshold; keep, or lower to 0.80.
2. Zero-shot normalisation for CMViT in non-Columbus cities (Columbus vs city-specific mean/std) — settled empirically by whichever reproduces the manuscript's Table 4.

