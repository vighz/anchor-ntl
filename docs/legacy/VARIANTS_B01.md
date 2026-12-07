# Tested variants of ANCHOR

> **Legacy.** Variants of ANCHOR-B01, the earlier model. For the paper model's ablations see `results/paper/tables/B24_TABLES.md` ("ANCHOR variants") and `ANCHOR_improved/configs/experiments/small/`.

Every variant below was trained (3 seeds unless noted) and scored on CMViT's test in
`fusion-prior-ablation-ntl/`. ANCHOR's median R²_COD is 0.8540 ± 0.0004 (seed 0: 0.8536).

## Ready to run here (`configs/variants/`)

These are a few keys over `configs/anchor.yaml` and run with the clean trainer. The trained
checkpoints of the six marked † are in `checkpoints/variants/<name>/` (converted from the
original runs; each reproduces its published per-case scores, checked on 50 cases), so they
can be scored without retraining:
`python -m anchor_ntl.eval.cmvit_test --method anchor --checkpoint checkpoints/variants/k16/seed0.pt`.

| config | change | original run | median R²_COD |
|---|---|---|---|
| `k8.yaml` † | 8 nearest visible pixels | `p30_ep200_retr8lin_simple__attention` (seed 0) | 0.8525 |
| `k16.yaml` † | 16 | `p30_ep200_retr16lin_simple__attention` (seed 0) | 0.8535 |
| `k64.yaml` † | 64 | `p30_ep200_retr64lin_simple__attention` (seed 0) | 0.8538 |
| `no_prior_features.yaml` † | no f_p in the question | `..._simple_nofp__attention` | 0.8476 ± 0.0007 |
| `prior_features_in_e2.yaml` † | f_p as encoder-2 channels instead | `..._simple_fpE2__attention` | 0.8464 ± 0.0013 |
| `e2_blanking.yaml` † | encoder-2 image zeroed on 30 % of training nights | `p30_ep200_retr32lin_nostats__attention` | 0.8530 ± 0.0005 |
| `no_linear_loss.yaml` | log-space loss only | closest: `p30_ep200_retr32__attention`* | 0.8517 ± 0.0006 |
| `direct_head.yaml` | predict the value, not p30 + alpha*sigma*r | closest: `p30_ep200_retr32lin_direct__attention`* | 0.8495 ± 0.0012 |
| `no_retrieval.yaml` | no local read | closest: `p30_ep200_lin__attention`* | 0.8460 ± 0.0008 |

\* Those runs also had the helper statistics live and encoder-2 blanking on, so they are not
exactly this config; both settings were shown to make no difference (Table 1g). Their
checkpoints cannot be converted exactly (the live helper statistics have no slot in the clean
model), so these three need retraining with the clean trainer if wanted.

## Attention-only fusion, f_p and daytime layers (clean trainer, 2026-10)

All use attention-only fusion (`fusion_mlp: false`; `fusion_attention_only.yaml` scored
0.8537 ± 0.0011, `results/cmvit_test/FUSION_ATTENTION_ONLY.md`). `query_features` names the
pixel-question features and `prior_channels` the encoder-2 channels; besides the five f_p
rasters both accept the static daytime planes of `anchor_ntl/data/exo_layers.py`
(`ndvi`, `aef_pca16`, and `<name>_mean3x3`), built once with
`python -m anchor_ntl.data.exo_layers build`. The daytime-layer arms have no f_p and pair
against `attn_no_fp`. Results (3 seeds, paired deltas per seed vs the control):
`results/cmvit_test/ATTN_NOFP_DAYTIME.md`.

| config | pixel question | encoder 2 | params | median R²_COD |
|---|---|---|---|---|
| `attn_no_fp.yaml` | position only | p30 | 262,699 | 0.8478 ± 0.0003 |
| `attn_p30_query.yaml` | p30 | p30 | 306,139 | 0.8508 ± 0.0018 |
| `attn_no_fp_query_ndvi.yaml` | NDVI, NDVI 3x3 mean | p30 | 306,171 | 0.8476 ± 0.0009 (paired +0.0007) |
| `attn_no_fp_query_aef16.yaml` | AlphaEarth PCA-16, its 3x3 mean | p30 | 307,131 | 0.8486 ± 0.0013 (paired +0.0009) |
| `attn_no_fp_e2_ndvi.yaml` | position only | p30, NDVI | 262,763 | 0.8470 ± 0.0010 (paired -0.0001) |
| `attn_no_fp_e2_aef16.yaml` | position only | p30, AlphaEarth PCA-16 | 263,723 | 0.8481 ± 0.0007 (paired +0.0006) |

## Tested, not ported (code lives in the experiment folders)

| idea | where | result |
|---|---|---|
| distance-weighted retrieval, K = 64 | `fusion-prior-ablation-ntl` `retr_dist_bias` | 0.8520, ties K = 32 |
| weight averaging (EMA) | `fp_model.EMAValLoss` | −0.0001 to −0.0037, not used |
| helper statistics (p_std, staleness, distance to nearest visible pixel, local cloud fraction) | `cond_loader` | no effect, removed |
| bigger latent, CMViT-size model | `dual-encoder-senseiver-ntl`, `p30_big_ep300` | median unchanged |
| fusion by MLP / average / concatenation | `p30__{mlp,average,concat}` | tie / tie / worse |
| extra encoder-2 inputs: snow, rain, calendar, NDVI, Sentinel-2 colour, AlphaEarth | `exogenous-prior-senseiver-ntl`, `p30_{snow,precip,time,ndvi}` | no gain |
| temporal histories, yearly same-date nights | `conditional-senseiver-ntl/temporal-senseiver` | no gain |
| 10-night prior instead of 30 | `p10_ep200__attention` | −0.008 |
| post-hoc calibration, seed ensemble | `scripts/stage0_diagnostics.py` | ≤ +0.0005 |

To port one: add an `AnchorConfig` option whose default reproduces ANCHOR, implement it in
`anchor_ntl/model/`, add a `configs/variants/<name>.yaml`, and extend the parity test.
