# ANCHOR architecture

> **Legacy.** This describes ANCHOR-B01, the earlier 307K-parameter model (`anchor_ntl/model/`). The paper's model is described in [../ARCHITECTURE.md](../ARCHITECTURE.md).

ANCHOR fills cloud-hidden pixels of one night's 224 x 224 Columbus radiance image. Each
hidden pixel is predicted from three kinds of evidence: a summary of the whole night, a
summary of what the city usually looks like, and the pixel's own nearest visible
neighbours. Code: `anchor_ntl/model/`. Numbers below are ANCHOR's (`configs/anchor.yaml`).

```
tonight's visible pixels ---------> encoder 1 --> h1 (4 x 16) --+
                                                                +--> fusion --> h3 (4 x 16)
30-night prior image (all pixels) -> encoder 2 --> h2 (4 x 16) --+                 |
                                                                                   v
hidden pixel: question (164) --> read h3 --> emb0 --> read its 32 nearest visible pixels
                                                       --> emb --> head --> p30 + alpha*sigma*r
```

## Inputs

All values are in the model's normalised space: radiance -> log1p -> min-max to [0, 1]
(`log_lmin`, `log_lmax` in the config).

| input | what it is | used by |
|---|---|---|
| visible pixels | tonight's value at every visible pixel | encoder 1, local read |
| p30 | each pixel's mean over its last 30 clear nights, all strictly before tonight (the "strict" prior; `data_products/priors/`) | encoder 2, local read, output anchor, f_p |
| p_std30 | the same window's standard deviation | f_p |
| position code | 128 numbers per pixel: sin and cos of the row and column coordinate at 32 frequencies (1 to 112 cycles across the image), `blocks.fourier_positions` | every token and question |
| f_p | 5 local prior features at the hidden pixel: p30, its 3 x 3 mean and sd, its gradient magnitude, p_std30; standardised with training-night statistics (`fp_mean`, `fp_std`) | the pixel question |

## Encoders (`encoders.LatentEncoder`, Perceiver / Senseiver)

Both encoders have the same shape and separate weights.

* Encoder 1 tokens: one per visible pixel, `[value, position code]` (129 numbers).
* Encoder 2 tokens: one per pixel of the image (50,176), `[standardised p30, position code]`.

Tokens are projected to 64 channels. A learned array of 4 latents x 16 channels then reads
them: cross-attention (latents ask, tokens answer, 2 heads), then 3 self-attention layers
among the latents (2 heads). That round runs once with its own weights, then a second round
runs twice with shared weights. The output is a 4 x 16 summary: h1 for tonight, h2 for the
prior. Attention cost is linear in the number of tokens.

## Fusion

`h3 = h1 + Attention(LayerNorm(h1) <- LayerNorm(h2))`, then `h3 = h3 + MLP(h3)`: one
pre-norm cross-attention block (2 heads, `blocks.CrossAttentionBlock`). Tonight's summary
asks, the prior answers, and the residual keeps tonight's evidence in charge (the prior's
share of h3 was measured at about 27 %). Attention, MLP and averaging tied on R²; concatenation
was worse; attention halved the bias.

## Decoder (`decoder.PixelDecoder`)

For each hidden pixel:

1. **Question (164 numbers):** position code (128) | 4 reserved zeros | f_p through a small MLP
   (5 -> 32 -> 16, last layer starts at zero; in training f_p is zeroed for 30 % of queries)
   | a learned 16-number vector.
   The 4 reserved channels are always zero: they held four "helper statistics" that were
   switched off after an ablation showed no effect. They stay because the trained LayerNorms
   normalise over all 164 channels; a model trained from scratch can drop them
   (`reserved_query_channels: 0`).
2. **Global read:** the question cross-attends to h3 (1 head) -> emb0.
3. **Local read (retrieval):** the pixel's K = 32 nearest visible pixels (KD-tree on row,
   column), each a token `[value, p30, value - p30, position code, dy, dx, dist]` (134 -> 64,
   distances in units of 32 px). emb0 cross-attends to them (1 head) -> emb1, and
   `emb = emb0 + g * (emb1 - emb0)` with g a single learned number that starts at 0, so
   training begins from the model without retrieval. g is fixed after training (|g| about 0.1;
   the per-pixel adaptivity is in the attention weights and in emb1).
4. **Head:** `r = Linear(emb)`, `alpha = sigmoid(Linear(emb))` (starts at 0.5, ends near 1),
   `y = p30 + alpha * sigma * r` with sigma = 0.0379 (the training anomaly scale). The model
   predicts tonight's departure from the usual value.

## Training (`train/anchor_train.py`, `model/loss.py`)

* Data: Columbus, training nights up to 2023-03-11 (1,984), validation 2023-03-12 to
  2024-03-11 (192), test nights never used.
* Batch: 3 nights; CMViT's cloud-mask generator hides U(0.65, 0.85) of each night's 2 x 2
  patches; 2,048 hidden pixels per night are the queries.
* Loss: brightness-weighted squared error in log space + the same on the departure term +
  0.02 x CMViT's own loss (squared error in linear radiance z-units, Huber beyond 1 z). The
  last term restores weight on bright pixels, which log space under-weights.
* Adam, learning rate 1e-4, 200 epochs; keep the epoch with the lowest validation loss.

## What each part is worth (3 seeds, RESULTS Tables 1f-1h)

| change from ANCHOR | median R²_COD |
|---|---|
| ANCHOR | 0.8540 |
| no local read (retrieval) | about −0.008 |
| no f_p in the question | −0.0064 |
| f_p moved into encoder 2 instead | −0.0076 |
| predict the value directly (no p30 + alpha*sigma*r) | about −0.003 |
| K = 8 / 16 / 64 instead of 32 (seed 0) | −0.0011 / −0.0001 / +0.0002 |
| helper statistics on, or encoder-2 blanking on | ±0.0006, no effect |
