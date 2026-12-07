# ANCHOR architecture (the paper model)

ANCHOR fills cloud gaps in one night of VIIRS Black Marble radiance (VNP46A2, 224 x 224 pixels
at 15 arc-seconds). It predicts every hidden pixel as a learned correction to that pixel's
30-observation prior, **P30**. The correction comes from tonight's visible pixels, the six
previous nights, the prior map itself, and the hidden pixel's 32 nearest visible neighbours.

The model has **33,843 trainable parameters**, fewer than CMViT's 39,812 trainable parameters
(CMViT's 541,612 total includes 501,800 frozen sin-cos position entries). In the code and the
checkpoint names it is the configuration **S20E2s**:
`ANCHOR_improved/configs/experiments/small/S20E2s.yaml`, merged onto
`ANCHOR_improved/configs/base.yaml`. The class is `anchor_improved.models.anchor.AnchorImproved`.

This page describes only what that configuration executes. The code also contains switches for
experiments that are not part of the paper (weather, calendar and static inputs, dense fusion,
a second prior, and others). With the paper configuration they are off, and the "Not in the
model" section below lists them. The earlier 307K-parameter model (B01) is described in
[legacy/ARCHITECTURE_B01.md](legacy/ARCHITECTURE_B01.md).

```
 tonight (visible px) ─┐
 6 previous nights ────┼─► E1: masked 4x4 patch tokens ─► 1 temporal block ─► pool ─► 2 Swin ─► F1 (56x56x16)
 P30 map (residual) ───┘        + fixed sin-cos position + day-offset embedding                  │
 P30 map (standardised) ─┬─► (added to every patch token)                                         └─► 4 latents ─► h1
                         └─► E2: conv stem ─► 1 Swin @56 ─► F2_56 ─► merge ─► 1 Swin @28 ─► F2_28

 hidden pixel x ─► [Fourier PE(x), F1(x), proj(F2_56(x), F2_28(x))] ─► MLP ─► q ─► cross-attend h1 ─► emb0
 32 nearest visible pixels of x ─► tokens [y - P30, km offsets, QA bit, y] ─► cross-attention from emb0 ─► emb1
 emb = emb0 + g (emb1 - emb0)  ─►  r, alpha  ─►  y_hat(x) = P30(x) + alpha * sigma * r  ─►  radiance
```

## Data and the prior

| item | definition | code |
|---|---|---|
| product | VNP46A2 Collection 1 `DNB_BRDF-Corrected_NTL`, nW cm⁻² sr⁻¹, 224 x 224 tile per city | `anchor_ntl/data/field_store.py` |
| valid pixel | finite radiance (on these files, exactly `Mandatory_Quality_Flag` ≠ 255). No further QA filter | same |
| transform | x = clip(log1p(L) / 8.2404118, 0, 1); inverse L = expm1(8.2404118 x), applied to the output without clipping | `ANCHOR_improved/src/anchor_improved/evaluation/evaluate.py` |
| **P30_t** | for each pixel, the arithmetic mean of the transformed values x over its last ≤ 30 finite observations from frames **strictly before** night t (a ring buffer). In radiance this is exp(mean log(1 + L)) − 1, not a mean radiance, and not a 30-day window: on test nights the 30 observations reach back a median of 67 days | `anchor_ntl/priors/strict_bank.py` |
| fallbacks | tile mean for never-seen pixels (0.013 % of pixel-frames), else 0 (0.021 %) | same |
| split (Columbus) | CMViT's fixed windows: train 2012-01-19 … 2023-03-11 (1,984 usable nights), val 2023-03-12 … 2024-03-11 (192), test 2024-03-12 … 2025-01-31 (171) | `data_products/fields/columbus/split_idx.json` |

The target night never enters P30_t. The six history nights may enter it when they are finite.

### Where P30 enters the model (five routes)

| route | form | code (`ANCHOR_improved/src/anchor_improved/`) |
|---|---|---|
| 1. E1 residual channel | (y_k − P30_t) · m_k for every night k = 0…6, always with the target-date map | `models/e1_dynamic.py` (`E1Dynamic.forward`) |
| 2. E1 early-concat channel | standardised P30_t, (P30 − 0.14727) / 0.12412, patched 4 x 4 and added to every night's token through W_x (16→16, no bias) | `models/e1_dynamic.py` (`MaskedPatchEmbed`), `data/batches.py` |
| 3. E2 input | the same standardised map, E2's only channel | `models/e2_auxiliary.py` |
| 4. retrieval residual | δ_i = y_t(x_i) − P30_t(x_i) at each neighbour | `models/retrieval.py` (`Retrieval.tokens`) |
| 5. output anchor | ŷ = P30_t(x) + α σ r | `models/head.py` (`PriorAnchoredHead`) |

The standardiser (mean 0.1472726, sd 0.1241154) is fitted on 48 random training nights
(`data/features.py`, `FeatureSet._fit`) and stored in each checkpoint's `feature_stats`.

## E1: the dynamic encoder (width 16)

Inputs: seven calendar dates d_t, d_t − 1, …, d_t − 6. A date without a product file becomes an
all-missing night; it is not skipped. On the target night only the **visible** pixels carry
values and mask bits; the history nights use their own valid masks. Two runtime assertions
guard against leakage: "hidden target pixel leaked into E1" and "hidden pixel retrieved"
(`data/batches.py`).

| step | operation | output |
|---|---|---|
| 1 | v_k = y_k · m_k; r_k = (y_k − P30_t) · m_k | 2 channels per night |
| 2 | unfold 4 x 4 patches (56 x 56 = 3,136 per night). token = (W_v · [v; r] + b_v) · 16 / max(n, 1) + W_m · mask bits + w_c · coverage + W_x · patch(standardised P30), where n is the number of valid pixels in the patch | (7, 3136, 16) |
| 3 | a patch with no valid pixel gets a learned `missing` token (+ W_x term); then LayerNorm | |
| 4 | + fixed 2-D sin-cos position table (0 parameters) | |
| 5 | + day-offset embedding: MLP of [sin, cos](2πΔ / 2^j), j = 1…8, Δ ∈ {0, −1, …, −6}. No calendar date | |
| 6 | per patch: prepend a learned null token, mask invalid night-patches as keys, 1 self-attention block (4 heads) across the nights | (3136, 8, 16) |
| 7 | pool the 8 tokens with one learned query (cross-attention, 4 heads) | (3136, 16) |
| 8 | 2 Swin blocks on the 56 x 56 map (window 7, shifts 0 then 3, 4 heads), LayerNorm → **F1** | (56, 56, 16) |
| 9 | 4 learned latents cross-attend all F1 tokens (2 heads), then 1 latent self-attention block → **h1** | (4, 16) |

## E2: the prior encoder (width 16)

| step | operation | output |
|---|---|---|
| 1 | Conv3x3 1→8, GELU; Conv3x3 8→16 stride 2, GELU; Conv3x3 16→16 stride 2; LayerNorm | (56, 56, 16) |
| 2 | 1 Swin block, **unshifted** windows (window 7, 4 heads) → **F2_56** | (56, 56, 16) |
| 3 | Conv2x2 stride 2, LayerNorm, 1 unshifted Swin block → **F2_28** | (28, 28, 16) |

E1 and E2 are not fused with each other. E2 reaches the prediction only through the decoder's
samples of F2_56 and F2_28.

## Decoder (one hidden pixel x at a time, any number in parallel)

1. Fourier position code of x: 8 frequency bands, 32 values.
2. Bilinear samples at the pixel centre: F1(x), F2_56(x), F2_28(x) (16 values each).
3. s = Linear(32→16)([F2_56(x), F2_28(x)]).
4. q = LayerNorm(Linear(GELU(Linear(64→16)([PE, F1(x), s]) + q_out))).
5. Global read: q cross-attends the 4 latents h1 (2 heads), plus an MLP → **emb0**.

`models/query_decoder.py` (`QueryDecoder`).

## Retrieval: the local read

- **Neighbours.** A KD-tree over the visible pixels of the target night (pixel-index distance)
  returns the 32 nearest visible pixels of x (`data/batches.py`, `SceneBuilder.neighbours`).
  Hidden pixels and other nights are never retrieved.
- **Tokens.** Each neighbour gives 7 fields: δ = y − P30_t; dy, dx and distance in km (÷ 5);
  dt (always 0, so inert); the strict-clear QA bit; and raw y. An MLP (7→16→16) embeds them.
- **Read.** emb0 cross-attends the 32 tokens (4 heads), plus an MLP, giving emb1.
- **Gate.** emb = emb0 + g · (emb1 − emb0). g is one learned scalar, initialised at 0, with no
  sigmoid. Trained values: +0.296, +0.298, +0.324 (seeds 42, 43, 44). It is not a probability.

`models/retrieval.py` (`Retrieval`).

## Head

r = Linear(16→1)(emb), α = sigmoid(Linear(16→1)(emb)), and

    ŷ(x) = P30_t(x) + α · σ · r,     σ = 0.03793291 (fixed)

σ is the standard deviation of (truth − P30) on synthetic-cloud pixels of 12 training-period
nights. α gates the correction; it is not an uncertainty (its training mean is 0.998–0.9999).
`models/head.py` (`PriorAnchoredHead`).

## Loss

All terms are over the hidden pixels queried in a batch; y is the transformed truth, L(z) its
radiance, and B = sigmoid((L(y) − 7.00674915) / 17.97350311) a brightness weight
(`anchor_ntl/model/loss.py`, imported unchanged by `training/trainer.py`):

    loss = Σ B (ŷ − y)² / Σ B                         reconstruction
         + 1.0  · Σ B (σ r − (y − P30))² / Σ B         anomaly (uses r without α)
         + 0.02 · Σ B · 2 Huber₁(z(ŷ) − z(y)) / Σ B    linear-radiance term, z(·) = (L(·) − 7.0067) / 17.9735

## Training

| item | value |
|---|---|
| batch | 3 training nights per step. Each gets a fresh CMViT-style 2 x 2-patch mask covering U(0.65, 0.85) of the tile and up to 2,048 hidden query pixels |
| steps | 661 per epoch x **800 epochs**, from scratch |
| optimiser | Adam, learning rate 1e-4 constant, no weight decay, no gradient clipping, fp32 |
| checkpoint | the epoch with the lowest loss on a fixed validation bank (192 val nights x 2 masks at 75 %); best epochs 719, 783, 793 |
| seeds | 42, 43, 44 |
| compute | about 10 h per seed on one V100 (0.67 min per epoch), peak memory 0.73 GB |

`ANCHOR_improved/scripts/train.py` and `ANCHOR_improved/src/anchor_improved/training/trainer.py`.

## Parameter count

| component | parameters |
|---|---|
| E1 | 16,536 |
| E2 | 10,472 |
| decoder | 4,144 |
| retrieval | 2,657 |
| head | 34 |
| **total trainable** | **33,843** |

32 of these are inert: the `missing` token (masked out wherever it appears) and the weights of
the always-zero dt field. The fixed sin-cos position table is a buffer, not a parameter.

## Not in the model

With the paper configuration the following code paths are switched off. They exist because the
same code base was used for the experiments that led to this model.

- calendar, weekday, holiday or target-date embeddings (`data.time_features: []`);
- weather, snow, lunar or any other covariate (`data.weather_features: []`);
- OSM, land use, population or AlphaEarth inputs (E2 and the early-concat channel take only P30);
- a per-pixel P30 scalar in the query (`query.prior_scalar_mlp: false`; the batch still builds `p30z`, which is never read);
- any E1–E2 fusion (`e2.global_latent: false`, `e2.dense_fusion: none`);
- a learned position table (`e1.pos_embed: sincos`);
- multi-night retrieval, a second prior, a dual anchor (`data.prior2: none`, `head.dual_anchor: false`);
- uncertainty estimates.

## ANCHOR, same input as CMViT (shipped Last_30)

The paper also reports this network trained with CMViT's own second input in place of P30:
NASA's shipped composite **Last_30** (the linear mean of the last 30 nights with
`Mandatory_Quality_Flag` = 0 strictly before t). It replaces P30 on all five routes and in the
loss, and everything else is identical (configuration
`ANCHOR_improved/configs/experiments/small/ANCHOR_composite.yaml`, 33,843 parameters). Its
inputs are built by `ANCHOR_improved/scripts/build_last30_prior.py` and equal CMViT's own test
copy (`data_products/fields/<city>/last30_test.npy`) exactly. It answers whether ANCHOR's
advantage over CMViT comes from the prior: with CMViT's input it still beats CMViT on
Benchmark A (paired ΔR² +0.0145 [+0.0102, +0.0192]). Its σ is refitted on all training nights
(0.04384), so its small differences from ANCHOR are not attributed to the composite.

## Code map

| file (`ANCHOR_improved/src/anchor_improved/`) | role |
|---|---|
| `config.py` | strict YAML merge (`base:` chains), validation, config hash |
| `paths.py` | every path, resolved from the repository layout |
| `data/store.py` | `CityData`: one city's fields, P30, QA layers, calendar history, km per pixel |
| `data/features.py` | input channels and their train-only standardisation |
| `data/batches.py` | `SceneBuilder`: one night → model inputs (masks, queries, neighbours) with leakage assertions |
| `data/priors.py` | alternative priors (the Last_30 composite for the same-input variant) |
| `models/blocks.py` | attention blocks, Swin block, Fourier code, bilinear sampling |
| `models/e1_dynamic.py`, `models/e2_auxiliary.py` | the two encoders |
| `models/query_decoder.py`, `models/retrieval.py`, `models/head.py` | decoder, local read, head |
| `models/anchor.py` | `AnchorImproved`: `encode` once per night, `decode` any block of pixels |
| `training/trainer.py`, `training/losses.py` | training loop; the loss (calls `anchor_ntl.model.loss`) |
| `evaluation/evaluate.py` | Benchmark A / B scoring with the frozen masks and the benchmark's per-case metric |
| `models/senseiver.py` | the plain Senseiver baseline, retrained in the same framework (official code, unchanged) |

Every statement on this page was verified against the code and the trained checkpoints. The
verification record, with file and line references for the training-time code, is the method
audit kept with the paper's working files (`S20E2s_METHOD_SOURCE_AUDIT.md`, §1–§9).
