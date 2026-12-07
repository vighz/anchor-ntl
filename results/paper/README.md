# Results behind the paper

## `tables/`: the paper's generated tables (reference values)

| file | what |
|---|---|
| `B24_TABLES.md`, `B24_tables.json` | every method on Benchmark A, Benchmark B (all, ≥ 80 % missing, by missing band, by mask kind), the five cities (zero-shot and fine-tuned), the ANCHOR variants and the per-pixel strata |
| `B24_significance.json` | paired ANCHOR − X per night with 7-night block-bootstrap intervals, for every row above |
| `A25_TABLES25.md`, `A25_tables25.json`, `A25_significance25.json` | the same tables with the same-input variant (ANCHOR_composite) added; its paired intervals |
| `CITIES_VS_CMVIT_S20E2s.md` / `.json`, `CITIES_VS_CMVIT_ANCHOR_composite.md` / `.json` | per-city comparison with CMViT's printed and re-scored values, both normalisations, fine-tunes |

They were generated in the training workspace by the paper's table scripts. The label
"ANCHOR, same input as CMViT (shipped Last_30)" in `B24_TABLES.md` was applied after generation;
the JSON files keep the scripts' key `NASA-trained ANCHOR (ANCHOR_composite)` (B24) or
`ANCHOR_composite` (A25). Values are unchanged.

## `columbus/`: per-case scores

| folder | content |
|---|---|
| `S20E2s_seed{42,43,44}_full/` | ANCHOR: `metrics_test.csv` (Benchmark A, 8,550 cases), `metrics_trackb.csv` (Benchmark B, 2,835 cases), and the `.json` summaries, including validation |
| `ANCHOR_composite_seed{42,43,44}_full/` | the same for the same-input variant |
| `trackb_reference/` | CMViT-924 (`cmvit_trackb_native.npz`, arm `orig`: CMViT's native 75 % patch rule) and NASA's composite (`cmvit_trackb.npz`, arm `nasa30`) on Benchmark B, as per-case sums `[n, Σe, Σ|e|, Σe², Σy, Σy²]` |

One CSV row = one case (test night, mask). Columns: `frame_idx, date, iter` (mask index),
`seed` (mask seed), `N` (hidden pixels scored), `R2_COD` (1 − SSE/SST, the headline), `R2`,
`NRMSE_mu`, `NRMSE`, `RMSE`, `MAE`, `Bias` (mean of prediction − truth), then `MedAE`, `P90AE`,
`P95AE`, `Pearson_r`, the same metrics for P30 alone on the same pixels (`*_p30`),
`missing_frac` and `latency_ms`. Radiance is in nW cm⁻² sr⁻¹.

CMViT-924 and NASA's composite on Benchmark A are in `../cmvit_test/metrics_{cmvit924,nasa30}.csv`
(byte-identical to the files the paper's tables read).
`ANCHOR_improved/scripts/paper_headline.py --check` recomputes the Columbus rows from these files
and compares them with `tables/`. The per-case scores of the other baselines, the cities and the
variants are in the Zenodo record.
