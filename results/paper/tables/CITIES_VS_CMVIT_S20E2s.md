# ANCHOR_improved S20E2s vs CMViT across cities

Model: S20E2s trained on Columbus for 800 epochs (33,843 params, 0.85 x CMViT's 39,812 trainable) (`runs/S20E2s_seed{42,43,44}_full`).
Every row is scored on the same cases: each city's full test set × 50 CMViT masks at 75 %, withheld pixels only (manuscript Tables 3–4 protocol).
Values are medians over cases; ours = mean ± sd of the 3 per-seed medians. R² = COD (1 − SSE/SST), NRMSE = RMSE / city mean radiance, MAE and Bias in nW cm⁻² sr⁻¹.
CMViT paper = printed values (2 decimals); CMViT exact = released weights re-scored here on the identical cases (ckpt-924 with city normalisation; released fine-tuned ckpt-999).
Paired: per test night (mean over masks), ours − CMViT exact, 7-day block bootstrap 95 % CI; nights won = share of nights where ours has the higher R².

## Step 1: zero-shot, Columbus-trained weights (CMViT Table 4)

Ours (city norm) follows the paper: input standardisation refitted on each city's training split. Ours (Columbus norm) keeps Columbus statistics.

| City | Method | R² | NRMSE | MAE | Bias |
|---|---|---|---|---|---|
| Columbus | CMViT (paper) | 0.85 | 0.90 | 2.24 | 0.09 |
| Columbus | CMViT (exact) | 0.8447 | 0.916 | 2.268 | 0.096 |
| Columbus | Ours (in domain) | 0.8560 ± 0.0007 | 0.882 | 1.962 | -0.089 |
| Phoenix | CMViT (paper) | 0.86 | 0.69 | 4.31 | 0.62 |
| Phoenix | CMViT (exact) | 0.8587 | 0.742 | 4.328 | 0.639 |
| Phoenix | CMViT (exact, Columbus norm) | 0.8358 | 0.798 | 4.899 | 1.489 |
| Phoenix | **Ours, city norm** | 0.8513 ± 0.0026 | 0.760 | 4.097 | 1.117 |
| Phoenix | Ours, Columbus norm | 0.8657 ± 0.0011 | 0.726 | 3.786 | -0.121 |
| Dallas–Fort Worth | CMViT (paper) | 0.81 | 0.67 | 9.33 | 0.28 |
| Dallas–Fort Worth | CMViT (exact) | 0.8131 | 0.658 | 8.901 | 2.360 |
| Dallas–Fort Worth | CMViT (exact, Columbus norm) | 0.5805 | 0.966 | 13.747 | 10.229 |
| Dallas–Fort Worth | **Ours, city norm** | 0.7871 ± 0.0144 | 0.704 | 8.874 | 3.043 |
| Dallas–Fort Worth | Ours, Columbus norm | 0.8248 ± 0.0010 | 0.642 | 7.818 | -0.437 |
| Cairo | CMViT (paper) | 0.85 | 0.65 | 5.89 | 0.61 |
| Cairo | CMViT (exact) | 0.8496 | 0.651 | 5.887 | 0.638 |
| Cairo | CMViT (exact, Columbus norm) | 0.7695 | 0.817 | 7.717 | 4.491 |
| Cairo | **Ours, city norm** | 0.8339 ± 0.0127 | 0.685 | 5.724 | 2.141 |
| Cairo | Ours, Columbus norm | 0.8664 ± 0.0011 | 0.620 | 5.002 | -0.330 |
| Paris | CMViT (paper) | 0.83 | 0.49 | 3.29 | 0.52 |
| Paris | CMViT (exact) | 0.8260 | 0.496 | 3.312 | 0.523 |
| Paris | CMViT (exact, Columbus norm) | 0.8287 | 0.501 | 3.134 | 0.112 |
| Paris | **Ours, city norm** | 0.8354 ± 0.0069 | 0.498 | 2.848 | 0.729 |
| Paris | Ours, Columbus norm | 0.8577 ± 0.0014 | 0.466 | 2.587 | -0.046 |
| Xi'an | CMViT (paper) | 0.86 | 1.04 | 2.72 | 0.09 |
| Xi'an | CMViT (exact) | 0.8586 | 1.045 | 2.727 | 0.082 |
| Xi'an | CMViT (exact, Columbus norm) | 0.8590 | 1.043 | 2.725 | 0.157 |
| Xi'an | **Ours, city norm** | 0.8791 ± 0.0007 | 0.976 | 2.213 | -0.176 |
| Xi'an | Ours, Columbus norm | 0.8794 ± 0.0006 | 0.974 | 2.219 | -0.079 |

Paired vs CMViT exact (zero-shot):

| City | Ours | ΔR² [95 % CI] | ΔMAE [95 % CI] | nights won (R²) |
|---|---|---|---|---|
| Columbus | Ours (in domain) | +0.0135 [+0.0091, +0.0180] | -0.3465 [-0.4092, -0.2934] | 88% of 171 |
| Phoenix | **Ours, city norm** | -0.0068 [-0.0084, -0.0055] | -0.2807 [-0.3252, -0.2371] | 15% of 283 |
| Phoenix | Ours, Columbus norm | +0.0081 [+0.0069, +0.0094] | -0.6021 [-0.6382, -0.5653] | 96% of 283 |
| Dallas–Fort Worth | **Ours, city norm** | -0.0178 [-0.0294, +0.0006] | -0.1961 [-0.4464, +0.0058] | 18% of 210 |
| Dallas–Fort Worth | Ours, Columbus norm | +0.0257 [+0.0146, +0.0445] | -1.3055 [-1.4774, -1.1617] | 97% of 210 |
| Cairo | **Ours, city norm** | -0.0140 [-0.0203, -0.0089] | -0.1404 [-0.2265, -0.0616] | 27% of 268 |
| Cairo | Ours, Columbus norm | +0.0180 [+0.0148, +0.0216] | -0.9433 [-1.0046, -0.8870] | 91% of 268 |
| Paris | **Ours, city norm** | +0.0145 [-0.0000, +0.0406] | -0.5598 [-0.7709, -0.4072] | 53% of 135 |
| Paris | Ours, Columbus norm | +0.0519 [+0.0346, +0.0752] | -0.8986 [-1.0826, -0.7443] | 92% of 135 |
| Xi'an | **Ours, city norm** | +0.0187 [+0.0170, +0.0206] | -0.5033 [-0.5265, -0.4762] | 98% of 205 |
| Xi'an | Ours, Columbus norm | +0.0190 [+0.0174, +0.0208] | -0.4972 [-0.5212, -0.4691] | 98% of 205 |

## Step 2: fine-tuned on each city (CMViT Table 3)

CMViT fine-tunes Paris, Phoenix and Xi'an only (lr 2e-5 cosine to 1e-6, 1,000 epochs, final checkpoint). Ours: lr 2e-5 cosine to 1e-6, 200 epochs, checkpoint with the lowest city-validation loss, all 5 cities.

| City | Method | R² | NRMSE | MAE | Bias |
|---|---|---|---|---|---|
| Phoenix | CMViT pretrained (paper) | 0.86 | 0.69 | 4.31 | — |
| Phoenix | CMViT fine-tuned (paper) | 0.87 | 0.67 | 4.04 | — |
| Phoenix | CMViT fine-tuned (exact) | 0.8672 | 0.719 | 4.019 | 0.526 |
| Phoenix | Ours zero-shot (city norm) | 0.8513 ± 0.0026 | 0.760 | 4.097 | 1.117 |
| Phoenix | **Ours fine-tuned** | 0.8709 ± 0.0003 | 0.711 | 3.702 | -0.193 |
| Dallas–Fort Worth | CMViT pretrained (paper) | 0.81 | 0.67 | 9.33 | — |
| Dallas–Fort Worth | CMViT fine-tuned | not in the paper | | | |
| Dallas–Fort Worth | Ours zero-shot (city norm) | 0.7871 ± 0.0144 | 0.704 | 8.874 | 3.043 |
| Dallas–Fort Worth | **Ours fine-tuned** | 0.8323 ± 0.0003 | 0.626 | 7.661 | -0.500 |
| Cairo | CMViT pretrained (paper) | 0.85 | 0.65 | 5.89 | — |
| Cairo | CMViT fine-tuned | not in the paper | | | |
| Cairo | Ours zero-shot (city norm) | 0.8339 ± 0.0127 | 0.685 | 5.724 | 2.141 |
| Cairo | **Ours fine-tuned** | 0.8771 ± 0.0004 | 0.590 | 4.766 | -0.258 |
| Paris | CMViT pretrained (paper) | 0.83 | 0.49 | 3.29 | — |
| Paris | CMViT fine-tuned (paper) | 0.85 | 0.47 | 2.89 | — |
| Paris | CMViT fine-tuned (exact) | 0.8451 | 0.475 | 2.912 | 0.354 |
| Paris | Ours zero-shot (city norm) | 0.8354 ± 0.0069 | 0.498 | 2.848 | 0.729 |
| Paris | **Ours fine-tuned** | 0.8674 ± 0.0005 | 0.450 | 2.514 | -0.117 |
| Xi'an | CMViT pretrained (paper) | 0.86 | 1.04 | 2.72 | — |
| Xi'an | CMViT fine-tuned (paper) | 0.87 | 0.97 | 2.41 | — |
| Xi'an | CMViT fine-tuned (exact) | 0.8735 | 0.978 | 2.430 | 0.280 |
| Xi'an | Ours zero-shot (city norm) | 0.8791 ± 0.0007 | 0.976 | 2.213 | -0.176 |
| Xi'an | **Ours fine-tuned** | 0.8849 ± 0.0001 | 0.953 | 2.176 | -0.105 |

Paired, ours fine-tuned vs:

| City | Reference | ΔR² [95 % CI] | ΔMAE [95 % CI] | nights won (R²) |
|---|---|---|---|---|
| Phoenix | CMViT fine-tuned | +0.0061 [+0.0027, +0.0118] | -0.3458 [-0.3662, -0.3255] | 86% of 283 |
| Phoenix | ours zero-shot (fine-tune gain) | +0.0211 [+0.0196, +0.0227] | | |
| Dallas–Fort Worth | CMViT pretrained (no fine-tune exists) | +0.0358 [+0.0241, +0.0551] | -1.4895 [-1.6501, -1.3488] | 100% of 210 |
| Dallas–Fort Worth | ours zero-shot (fine-tune gain) | +0.0536 [+0.0468, +0.0595] | | |
| Cairo | CMViT pretrained (no fine-tune exists) | +0.0348 [+0.0308, +0.0394] | -1.1860 [-1.2539, -1.1199] | 100% of 268 |
| Cairo | ours zero-shot (fine-tune gain) | +0.0488 [+0.0428, +0.0568] | | |
| Paris | CMViT fine-tuned | +0.0288 [+0.0207, +0.0379] | -0.4978 [-0.5424, -0.4481] | 92% of 135 |
| Paris | ours zero-shot (fine-tune gain) | +0.0497 [+0.0307, +0.0617] | | |
| Xi'an | CMViT fine-tuned | +0.0113 [+0.0089, +0.0141] | -0.2956 [-0.3150, -0.2751] | 90% of 205 |
| Xi'an | ours zero-shot (fine-tune gain) | +0.0065 [+0.0059, +0.0068] | | |

## S20E2s vs F01 (same cases)

Paired per night: S20E2s − F01 (means over seeds 42, 43, 44), 7-day block bootstrap 95 % CI.

| City | Setting | S20E2s R² | F01 R² | ΔR² median | ΔR² per night [95 % CI] | ΔMAE per night [95 % CI] | nights won |
|---|---|---|---|---|---|---|---|
| Columbus | in domain | 0.8560 ± 0.0007 | 0.8587 ± 0.0003 | -0.0027 | -0.0038 [-0.0047, -0.0028] | +0.0312 [+0.0255, +0.0364] | 19% of 171 |
| Phoenix | zero-shot, city norm | 0.8513 ± 0.0026 | 0.8626 ± 0.0013 | -0.0113 | -0.0107 [-0.0119, -0.0096] | +0.2570 [+0.2410, +0.2752] | 5% of 283 |
| Phoenix | zero-shot, Columbus norm | 0.8657 ± 0.0011 | 0.8599 ± 0.0007 | +0.0058 | +0.0056 [+0.0050, +0.0060] | -0.0365 [-0.0410, -0.0310] | 96% of 283 |
| Phoenix | fine-tuned | 0.8709 ± 0.0003 | 0.8721 ± 0.0004 | -0.0012 | -0.0022 [-0.0027, -0.0017] | +0.0289 [+0.0234, +0.0337] | 12% of 283 |
| Dallas–Fort Worth | zero-shot, city norm | 0.7871 ± 0.0144 | 0.8160 ± 0.0008 | -0.0289 | -0.0305 [-0.0335, -0.0269] | +0.8802 [+0.8033, +0.9411] | 6% of 210 |
| Dallas–Fort Worth | zero-shot, Columbus norm | 0.8248 ± 0.0010 | 0.8147 ± 0.0020 | +0.0102 | +0.0100 [+0.0090, +0.0113] | -0.1022 [-0.1149, -0.0881] | 95% of 210 |
| Dallas–Fort Worth | fine-tuned | 0.8323 ± 0.0003 | 0.8350 ± 0.0006 | -0.0027 | -0.0041 [-0.0046, -0.0035] | +0.1011 [+0.0880, +0.1098] | 1% of 210 |
| Cairo | zero-shot, city norm | 0.8339 ± 0.0127 | 0.8556 ± 0.0009 | -0.0218 | -0.0194 [-0.0224, -0.0169] | +0.5348 [+0.5040, +0.5638] | 14% of 268 |
| Cairo | zero-shot, Columbus norm | 0.8664 ± 0.0011 | 0.8608 ± 0.0016 | +0.0056 | +0.0061 [+0.0056, +0.0066] | -0.0827 [-0.0916, -0.0728] | 96% of 268 |
| Cairo | fine-tuned | 0.8771 ± 0.0004 | 0.8811 ± 0.0006 | -0.0040 | -0.0048 [-0.0053, -0.0043] | +0.0866 [+0.0742, +0.0975] | 7% of 268 |
| Paris | zero-shot, city norm | 0.8354 ± 0.0069 | 0.8477 ± 0.0006 | -0.0123 | -0.0159 [-0.0198, -0.0096] | +0.2133 [+0.1884, +0.2328] | 24% of 135 |
| Paris | zero-shot, Columbus norm | 0.8577 ± 0.0014 | 0.8499 ± 0.0016 | +0.0077 | +0.0106 [+0.0078, +0.0131] | -0.0422 [-0.0503, -0.0307] | 98% of 135 |
| Paris | fine-tuned | 0.8674 ± 0.0005 | 0.8688 ± 0.0016 | -0.0013 | -0.0034 [-0.0047, -0.0011] | +0.0312 [+0.0163, +0.0405] | 30% of 135 |
| Xi'an | zero-shot, city norm | 0.8791 ± 0.0007 | 0.8722 ± 0.0003 | +0.0070 | +0.0066 [+0.0059, +0.0071] | -0.0398 [-0.0434, -0.0354] | 99% of 205 |
| Xi'an | zero-shot, Columbus norm | 0.8794 ± 0.0006 | 0.8727 ± 0.0003 | +0.0067 | +0.0066 [+0.0058, +0.0070] | -0.0347 [-0.0387, -0.0298] | 99% of 205 |
| Xi'an | fine-tuned | 0.8849 ± 0.0001 | 0.8855 ± 0.0003 | -0.0007 | -0.0004 [-0.0010, +0.0000] | +0.0141 [+0.0110, +0.0173] | 39% of 205 |

