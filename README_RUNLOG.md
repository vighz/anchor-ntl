# anchor-ntl — run log (Phases 0–2)

> **Note (2026-12-06, paper release).** Historical run log of the benchmark's construction (Phases 0–2). "ANCHOR" here means earlier models (T0, then B01). The paper's model is in `ANCHOR_improved/`; see README.md.

Benchmark of **ANCHOR** (= T0, `exogenous-prior-senseiver-ntl/configs/e2_mean.yaml`;
`MODEL_NAME` in `anchor_ntl/config.py`) against causal cloud-gap-filling baselines on VNP46A2.
Scope of this run (user decision 2026-10-11): **Phases 0–2 only, then stop for review.** CMViT is
**not** retrained (released checkpoint only; retrain deferred). No evaluation on the frozen
test sets. Read-only folders: `conditional-senseiver-ntl/` (incl. `temporal-senseiver/`),
`exogenous-prior-senseiver-ntl/`, `dual-encoder-senseiver-ntl/`, `REU-2025-Orry-main/`,
`columbus_ntl/`. All code here runs with `PYTHONDONTWRITEBYTECODE=1` so not even `__pycache__`
is written into them.

## Environment

* Host: shared node, 36 cores, 2 × RTX 4090; load average 85–100 throughout this run.
* Python venv `../.venv` (torch 2.5.1+cu121, unchanged — nothing was pip-installed; skimage is
  absent, so SSIM is implemented on scipy).
* GPU use: **only** the T0 regression retrain, on GPU 0, `set_per_process_memory_fraction(0.45)`
  (`anchor_ntl/config.py:gpu_guard`). The CMViT smoke test ran on CPU.

## Commands, in order

| step | command | wall | output |
|---|---|---|---|
| 0.1 snapshot read-only folders | `find … -printf '%p\t%s\t%T@'` | 1 min | `logs/readonly_snapshot_before.tsv` (7,245 files; lab copy only) |
| 0.4 T0 retrain, seed 0 | `python -m anchor_ntl.train.regression_t0 train --seed 0` (detached) | 7.9 h | `runs/regression/t0_e2_mean_seed0/` |
| 0.2 QF extraction (6 cities × 4,762 days, C1 tiles) | `python -m anchor_ntl.data.extract_qf --workers 10` | ~25 min | `data_products/qf_<city>.npz/_dates.csv` |
| 0.2 CMViT split reconstruction | `python -m anchor_ntl.data.cmvit_split_recon` | ~6 min | `results/cmvit_split_reconstruction.json` |
| 0.2 Last_30 audit | `python -m anchor_ntl.priors.last30_audit` | ~10 min | `results/last30_audit.json` |
| 0.2 data inventory | `python -m anchor_ntl.data.inventory` | ~3 min | `DATA_INVENTORY.md` |
| 0.3 CMViT smoke test (CPU) | `python -m anchor_ntl.methods.smoke_cmvit` | 1 min | `results/smoke_cmvit_columbus.json` |
| 0.3 CMViT inventory | `python -m anchor_ntl.methods.cmvit_inventory` | 1 min | `CMVIT_CHECKPOINTS.md` |
| 0.3 manuscript check | (search + reading) | — | `reports/CMVIT_PAGE_CHECK.md` |
| 1 mask bank + frozen sets | `python -m anchor_ntl.masks.bank` | ~20 min | `frozen/` (31 files, `MANIFEST.json`) |
| 1 tests | `python -m tests.test_frozen_sets` | ~10 min | PASS |
| 2 city constants | `python -m anchor_ntl.data.city_stats` | ~15 min | `frozen/city_stats.json` |
| 2 strata edges | `python -m anchor_ntl.eval.strata_edges` | 10 s | `frozen/strata_edges.json` |
| 2 metric tests | `python -m tests.test_metrics` | ~15 min | PASS; `results/metrics_unit_test_banked_t0.json` |
| 0.4 T0 compare + legacy score | `… regression_t0 compare --seed 0`; `… score --seed 0` | 1 h 15 min | PASS |
| 2 freeze | `python -m anchor_ntl.freeze` | 10 s | `PROTOCOL_FREEZE.md` |

## Phase status

* **Phase 0 — inventory:** done. `DATA_INVENTORY.md`, `CMVIT_CHECKPOINTS.md`,
  `reports/CMVIT_PAGE_CHECK.md`.
* **Phase 0 — CMViT smoke test:** PASS (strict state-dict load, 224 × 224 finite output on
  2023-01-08, CPU).
* **Phase 0 — T0 regression:** PASS (bit-exact; section below).
* **Phase 1 — mask bank + frozen sets:** done, tests PASS.
* **Phase 2 — metrics, strata, freeze:** done, tests PASS; `PROTOCOL_FREEZE.md` is PROVISIONAL
  with 5 OPEN items.

## T0 regression check (Phase 0.4)

The frozen trainer is loaded read-only by file path; only its output directory is redirected.
Criterion 1 (no test data): the per-epoch validation curve must be identical to the banked
`exogenous-prior-senseiver-ntl/runs/e2_mean_seed0` run. Criterion 2: the legacy-harness score
(176 × 30 seed-33 Orry masks — the old protocol `results/T0_REPRODUCTION.md` is measured on,
not the new frozen sets) must match the banked seed-0 median R² 0.85106 within 0.0005.

**STATUS: PASS (both criteria).**

| check | new (anchor-ntl path) | banked | difference |
|---|---|---|---|
| val curve, 120 epochs (val_R2/MAE/RMSE/Bias) | identical | `e2_mean_seed0` | max abs diff 0.0 |
| best epoch / best val R2 | 98 / 0.860542 | 98 / 0.860542 | 0 |
| legacy harness, 5,280 instances (R2/MAE/Bias/NRMSE_mu per instance) | median R2 0.851065 | 0.851065 (T0_REPRODUCTION.md 0.85106) | max abs diff 0.0, within tolerance 0.0005 |

Wall: training 00:05 to 07:58 (7.9 h at load ~100, 4.4 min/epoch, GPU 0); legacy scoring 1 h 14 min
(a first attempt hit a 1-h timeout I had set and was relaunched without one). Files:
`results/regression_t0_seed0_valcurve.json`, `results/regression_metrics_t0_seed0.csv`,
`runs/regression/t0_e2_mean_seed0/version_0/checkpoints/best-epoch=98.ckpt`.

## Decisions

1. **Collection 1 pinned.** GeoTIFFs == C1 tiles bit-for-bit (28,144 / 28,146 city-dates; the 2
   DFW mismatches and 1 Cairo date without a tif are skipped wherever radiance is read from tifs).
2. **QF layers from raw tiles.** Cloud mask, snow and lunar irradiance exist only in
   `h5_tiles/`; Columbus and Cairo windows are two-tile mosaics.
3. **Strict clear = finite ∧ MQF ∈ {0,1}** (cloud-confidence and cirrus are already implied in C1).
   "Top quality" read as MQF high quality, not cloud-mask-quality bits (those would drop 57–71 %
   of Phoenix/Cairo pixels). Kept as a stratum.
4. **CMViT smoke test on CPU** (user: no other GPU jobs) on the first 2023 date with ≥ 60 %
   finite radiance and a NaN-free x2 (2023-01-08). No metric: 2023 is inside CMViT's training set.
5. **CMViT x2 = the shipped `Last_30_Clear_Average` layer** (its own preprocessing). The audit
   shows it is ≈ mean of the last 30 strict-clear observations strictly before t.
6. **Released CMViT checkpoint used = Columbus checkpoint-4999** (final epoch; manuscript's
   5,000-epoch schedule). City fine-tunes = secondary; DFW fine-tune looks diverged, not used.
7. Mask-bank and eval-set parameters: see PROTOCOL_FREEZE.md §7. A first build wrote synthetic
   targets with 4 decimals, which tripped the realised ≥ target test by ≤ 5e-5; the target
   was written with 6 decimals and the sets rebuilt **before** anything read them.
8. City constants from training years ≤ 2022 only; Columbus µ = 6.548 (harness 7.007).
9. GHSL strata not built (no raster; downloads disabled).
10. The plan's 400 GPU-h budget is ignored (user); `gpu_hour_budget_total: null`.

## Failures / reruns

* `pkill -f` in a listing command killed its own shell (known gotcha) — reran without it.
* `city_stats` first failed on 2 DFW tif/h5 mismatch dates, then on 1 Cairo date with an h5 tile
  but no tif; fixed by using only tif-verified dates.
* Frozen sets rebuilt once (decision 7) before any consumer existed.

## Read-only verification

`logs/readonly_snapshot_before.tsv` vs `logs/readonly_snapshot_after.tsv` (written at the end
of the run): **7,245 files before and after, 0 differences** (path, size, mtime) in
conditional-senseiver-ntl/ (incl. temporal-senseiver/), exogenous-prior-senseiver-ntl/,
dual-encoder-senseiver-ntl/, REU-2025-Orry-main/, columbus_ntl/. The two snapshot files list the
private workspace's files and are kept in the lab copy only; they are not in the public release.

---

# Update 2026-10-14 — v2 protocol (findings from fusion-prior-ablation-ntl applied)

User decisions: ANCHOR = attention fusion, 200 epochs, min-val-loss checkpoint
(`fusion-prior-ablation-ntl/configs/p30_ep200__attention.yaml`); CMViT = published
checkpoint-924; per-city test windows after each CMViT cut-off; two tracks; NASA = 30-obs mean;
R2_COD headline, Pearson diagnostic. Nothing was run on OSC and nothing was evaluated on any
frozen test set.

| step | command | output | result |
|---|---|---|---|
| per-city windows | `anchor_ntl/splits.py` | — | Columbus == cmvit_pub (train ≤ 2023-03-11, val 2023-03-12 .. 2024-03-11) |
| CMViT 4999 → 924 | edit `methods/cmvit_released.py`; `python -m anchor_ntl.methods.smoke_cmvit` (CPU); `… cmvit_inventory` | `CMVIT_CHECKPOINTS.md` | ckpt-924 byte-identical to `CMVIT-Publication-main/CMViT_NTL_final/checkpoint-924.pth`; smoke PASS. The publication repo ships no city checkpoints |
| strict prior banks | `python -m anchor_ntl.priors.strict_bank --verify-columbus --cities phoenix dfw cairo paris xian --meta columbus` (~1 h) | `data_products/priors/<city>__columbus/` | Columbus rebuilt from the GeoTIFFs == `dual-encoder-senseiver-ntl/data/*_strict.npy` bit-for-bit; 0 % of pixels in any city exceed the Columbus normaliser ceiling |
| track B rebuild | `python -m anchor_ntl.masks.bank && python -m tests.test_frozen_sets` | `frozen/` | PASS; test anchors Columbus 81, Phoenix 144, DFW 122, Cairo 154, Paris 41, Xi'an 97 |
| city constants | `… data.city_stats && … eval.strata_edges` | `frozen/city_stats.json`, `strata_edges.json` | per-city train windows |
| track A freeze | `python -m anchor_ntl.masks.track_a` | `frozen/track_a/` | Columbus == cmvit_pub dates + masks (asserted); test scenes Phoenix 283 / Xi'an 205 / Paris 135 = the manuscript's published counts; DFW 210, Cairo 268; Cairo paper-µ 19.843 |
| freeze v2 | `python -m anchor_ntl.freeze` | `PROTOCOL_FREEZE.md` | 3 OPEN items |

Findings logged: (1) the Columbus checkpoints' log1p+minmax ceiling (lmax 8.2404) was fitted over
2012–2024 — kept for zero-shot use of those checkpoints, per-city training will use
train-window constants; (2) the publication repo defaults to the Columbus mean/std while the
manuscript says city-specific normalisation — Table 4 reproduction decides; (3) `strict` in
`strict_priors.py` means strictly-before-t over FINITE observations (MQF = 2 included), which is
the p30 every ANCHOR checkpoint was trained on.

Next (not started): zero-shot inference, track A, of CMViT-924 and the existing Columbus
ANCHOR-200 checkpoints on the five other cities (gate: reproduce Table 4 for CMViT).
