# ANCHOR_improved ANCHOR_composite vs CMViT across cities

Model: ANCHOR_composite = S20E2s with the city's own shipped 30-observation composite (Last_30, CMViT's input) replacing P30 on all five routes and in the loss (33,843 params, 800 epochs on Columbus) (`runs/ANCHOR_composite_seed{42,43,44}_full`).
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
| Columbus | Ours (in domain) | 0.8573 ± 0.0005 | 0.874 | 1.960 | -0.065 |
| Phoenix | CMViT (paper) | 0.86 | 0.69 | 4.31 | 0.62 |
| Phoenix | CMViT (exact) | 0.8587 | 0.742 | 4.328 | 0.639 |
| Phoenix | CMViT (exact, Columbus norm) | 0.8358 | 0.798 | 4.899 | 1.489 |
| Phoenix | **Ours, city norm** | 0.8536 ± 0.0040 | 0.755 | 4.102 | 1.294 |
| Phoenix | Ours, Columbus norm | 0.8670 ± 0.0011 | 0.722 | 3.778 | -0.180 |
| Dallas–Fort Worth | CMViT (paper) | 0.81 | 0.67 | 9.33 | 0.28 |
| Dallas–Fort Worth | CMViT (exact) | 0.8131 | 0.658 | 8.901 | 2.360 |
| Dallas–Fort Worth | CMViT (exact, Columbus norm) | 0.5805 | 0.966 | 13.747 | 10.229 |
| Dallas–Fort Worth | **Ours, city norm** | 0.7859 ± 0.0179 | 0.706 | 8.925 | 3.590 |
| Dallas–Fort Worth | Ours, Columbus norm | 0.8232 ± 0.0033 | 0.644 | 7.841 | -0.872 |
| Cairo | CMViT (paper) | 0.85 | 0.65 | 5.89 | 0.61 |
| Cairo | CMViT (exact) | 0.8496 | 0.651 | 5.887 | 0.638 |
| Cairo | CMViT (exact, Columbus norm) | 0.7695 | 0.817 | 7.717 | 4.491 |
| Cairo | **Ours, city norm** | 0.8343 ± 0.0099 | 0.686 | 5.730 | 2.332 |
| Cairo | Ours, Columbus norm | 0.8647 ± 0.0024 | 0.627 | 5.105 | -0.376 |
| Paris | CMViT (paper) | 0.83 | 0.49 | 3.29 | 0.52 |
| Paris | CMViT (exact) | 0.8260 | 0.496 | 3.312 | 0.523 |
| Paris | CMViT (exact, Columbus norm) | 0.8287 | 0.501 | 3.134 | 0.112 |
| Paris | **Ours, city norm** | 0.8413 ± 0.0014 | 0.489 | 2.776 | 0.768 |
| Paris | Ours, Columbus norm | 0.8588 ± 0.0007 | 0.462 | 2.563 | -0.038 |
| Xi'an | CMViT (paper) | 0.86 | 1.04 | 2.72 | 0.09 |
| Xi'an | CMViT (exact) | 0.8586 | 1.045 | 2.727 | 0.082 |
| Xi'an | CMViT (exact, Columbus norm) | 0.8590 | 1.043 | 2.725 | 0.157 |
| Xi'an | **Ours, city norm** | 0.8771 ± 0.0008 | 0.976 | 2.218 | -0.095 |
| Xi'an | Ours, Columbus norm | 0.8771 ± 0.0007 | 0.975 | 2.219 | -0.053 |

Paired vs CMViT exact (zero-shot):

| City | Ours | ΔR² [95 % CI] | ΔMAE [95 % CI] | nights won (R²) |
|---|---|---|---|---|
| Columbus | Ours (in domain) | +0.0145 [+0.0102, +0.0192] | -0.3393 [-0.3928, -0.2939] | 87% of 171 |
| Phoenix | **Ours, city norm** | -0.0036 [-0.0054, -0.0022] | -0.2770 [-0.3243, -0.2286] | 27% of 283 |
| Phoenix | Ours, Columbus norm | +0.0102 [+0.0090, +0.0114] | -0.6124 [-0.6476, -0.5761] | 100% of 283 |
| Dallas–Fort Worth | **Ours, city norm** | -0.0192 [-0.0317, +0.0001] | -0.1262 [-0.3912, +0.0891] | 19% of 210 |
| Dallas–Fort Worth | Ours, Columbus norm | +0.0238 [+0.0130, +0.0425] | -1.2762 [-1.4468, -1.1346] | 96% of 210 |
| Cairo | **Ours, city norm** | -0.0129 [-0.0180, -0.0083] | -0.1380 [-0.2294, -0.0547] | 29% of 268 |
| Cairo | Ours, Columbus norm | +0.0150 [+0.0118, +0.0187] | -0.8645 [-0.9253, -0.8084] | 82% of 268 |
| Paris | **Ours, city norm** | +0.0267 [+0.0119, +0.0518] | -0.6456 [-0.8445, -0.4947] | 76% of 135 |
| Paris | Ours, Columbus norm | +0.0538 [+0.0359, +0.0778] | -0.9124 [-1.0912, -0.7613] | 99% of 135 |
| Xi'an | **Ours, city norm** | +0.0193 [+0.0176, +0.0204] | -0.4969 [-0.5231, -0.4652] | 100% of 205 |
| Xi'an | Ours, Columbus norm | +0.0194 [+0.0176, +0.0205] | -0.4953 [-0.5218, -0.4632] | 100% of 205 |

## Step 2: fine-tuned on each city (CMViT Table 3)

CMViT fine-tunes Paris, Phoenix and Xi'an only (lr 2e-5 cosine to 1e-6, 1,000 epochs, final checkpoint). Ours: lr 2e-5 cosine to 1e-6, 200 epochs, checkpoint with the lowest city-validation loss, all 5 cities.

| City | Method | R² | NRMSE | MAE | Bias |
|---|---|---|---|---|---|
| Phoenix | CMViT pretrained (paper) | 0.86 | 0.69 | 4.31 | — |
| Phoenix | CMViT fine-tuned (paper) | 0.87 | 0.67 | 4.04 | — |
| Phoenix | CMViT fine-tuned (exact) | 0.8672 | 0.719 | 4.019 | 0.526 |
| Phoenix | Ours zero-shot (city norm) | 0.8536 ± 0.0040 | 0.755 | 4.102 | 1.294 |
| Phoenix | **Ours fine-tuned** | 0.8719 ± 0.0003 | 0.708 | 3.709 | -0.131 |
| Dallas–Fort Worth | CMViT pretrained (paper) | 0.81 | 0.67 | 9.33 | — |
| Dallas–Fort Worth | CMViT fine-tuned | not in the paper | | | |
| Dallas–Fort Worth | Ours zero-shot (city norm) | 0.7859 ± 0.0179 | 0.706 | 8.925 | 3.590 |
| Dallas–Fort Worth | **Ours fine-tuned** | 0.8344 ± 0.0003 | 0.622 | 7.649 | -0.309 |
| Cairo | CMViT pretrained (paper) | 0.85 | 0.65 | 5.89 | — |
| Cairo | CMViT fine-tuned | not in the paper | | | |
| Cairo | Ours zero-shot (city norm) | 0.8343 ± 0.0099 | 0.686 | 5.730 | 2.332 |
| Cairo | **Ours fine-tuned** | 0.8771 ± 0.0005 | 0.591 | 4.796 | -0.216 |
| Paris | CMViT pretrained (paper) | 0.83 | 0.49 | 3.29 | — |
| Paris | CMViT fine-tuned (paper) | 0.85 | 0.47 | 2.89 | — |
| Paris | CMViT fine-tuned (exact) | 0.8451 | 0.475 | 2.912 | 0.354 |
| Paris | Ours zero-shot (city norm) | 0.8413 ± 0.0014 | 0.489 | 2.776 | 0.768 |
| Paris | **Ours fine-tuned** | 0.8670 ± 0.0003 | 0.449 | 2.500 | -0.124 |
| Xi'an | CMViT pretrained (paper) | 0.86 | 1.04 | 2.72 | — |
| Xi'an | CMViT fine-tuned (paper) | 0.87 | 0.97 | 2.41 | — |
| Xi'an | CMViT fine-tuned (exact) | 0.8735 | 0.978 | 2.430 | 0.280 |
| Xi'an | Ours zero-shot (city norm) | 0.8771 ± 0.0008 | 0.976 | 2.218 | -0.095 |
| Xi'an | **Ours fine-tuned** | 0.8841 ± 0.0014 | 0.953 | 2.180 | -0.072 |

Paired, ours fine-tuned vs:

| City | Reference | ΔR² [95 % CI] | ΔMAE [95 % CI] | nights won (R²) |
|---|---|---|---|---|
| Phoenix | CMViT fine-tuned | +0.0083 [+0.0050, +0.0140] | -0.3382 [-0.3591, -0.3179] | 96% of 283 |
| Phoenix | ours zero-shot (fine-tune gain) | +0.0201 [+0.0187, +0.0217] | | |
| Dallas–Fort Worth | CMViT pretrained (no fine-tune exists) | +0.0386 [+0.0269, +0.0579] | -1.4943 [-1.6536, -1.3513] | 100% of 210 |
| Dallas–Fort Worth | ours zero-shot (fine-tune gain) | +0.0578 [+0.0504, +0.0645] | | |
| Cairo | CMViT pretrained (no fine-tune exists) | +0.0347 [+0.0306, +0.0394] | -1.1629 [-1.2306, -1.0974] | 100% of 268 |
| Cairo | ours zero-shot (fine-tune gain) | +0.0475 [+0.0420, +0.0545] | | |
| Paris | CMViT fine-tuned | +0.0296 [+0.0210, +0.0392] | -0.5027 [-0.5464, -0.4523] | 96% of 135 |
| Paris | ours zero-shot (fine-tune gain) | +0.0383 [+0.0238, +0.0478] | | |
| Xi'an | CMViT fine-tuned | +0.0123 [+0.0102, +0.0144] | -0.2891 [-0.3087, -0.2685] | 97% of 205 |
| Xi'an | ours zero-shot (fine-tune gain) | +0.0069 [+0.0059, +0.0079] | | |

## ANCHOR_composite vs S20E2s (same cases)

Paired per night: ANCHOR_composite − S20E2s (means over seeds 42, 43, 44), 7-day block bootstrap 95 % CI.

| City | Setting | ANCHOR_composite R² | S20E2s R² | ΔR² median | ΔR² per night [95 % CI] | ΔMAE per night [95 % CI] | nights won |
|---|---|---|---|---|---|---|---|
| Columbus | in domain | 0.8573 ± 0.0005 | 0.8560 ± 0.0007 | +0.0013 | +0.0010 [+0.0001, +0.0021] | +0.0072 [-0.0018, +0.0187] | 65% of 171 |
| Phoenix | zero-shot, city norm | 0.8536 ± 0.0040 | 0.8513 ± 0.0026 | +0.0023 | +0.0032 [+0.0026, +0.0038] | +0.0037 [-0.0033, +0.0120] | 80% of 283 |
| Phoenix | zero-shot, Columbus norm | 0.8670 ± 0.0011 | 0.8657 ± 0.0011 | +0.0013 | +0.0021 [+0.0018, +0.0024] | -0.0103 [-0.0132, -0.0078] | 78% of 283 |
| Phoenix | fine-tuned | 0.8719 ± 0.0003 | 0.8709 ± 0.0003 | +0.0010 | +0.0023 [+0.0018, +0.0027] | +0.0076 [+0.0051, +0.0100] | 75% of 283 |
| Dallas–Fort Worth | zero-shot, city norm | 0.7859 ± 0.0179 | 0.7871 ± 0.0144 | -0.0012 | -0.0014 [-0.0031, +0.0002] | +0.0699 [+0.0404, +0.1022] | 47% of 210 |
| Dallas–Fort Worth | zero-shot, Columbus norm | 0.8232 ± 0.0033 | 0.8248 ± 0.0010 | -0.0016 | -0.0019 [-0.0025, -0.0011] | +0.0293 [+0.0169, +0.0395] | 29% of 210 |
| Dallas–Fort Worth | fine-tuned | 0.8344 ± 0.0003 | 0.8323 ± 0.0003 | +0.0022 | +0.0028 [+0.0024, +0.0033] | -0.0048 [-0.0150, +0.0063] | 91% of 210 |
| Cairo | zero-shot, city norm | 0.8343 ± 0.0099 | 0.8339 ± 0.0127 | +0.0004 | +0.0012 [-0.0004, +0.0031] | +0.0024 [-0.0175, +0.0217] | 51% of 268 |
| Cairo | zero-shot, Columbus norm | 0.8647 ± 0.0024 | 0.8664 ± 0.0011 | -0.0016 | -0.0030 [-0.0037, -0.0022] | +0.0787 [+0.0673, +0.0904] | 29% of 268 |
| Cairo | fine-tuned | 0.8771 ± 0.0005 | 0.8771 ± 0.0004 | -0.0000 | -0.0001 [-0.0006, +0.0004] | +0.0231 [+0.0194, +0.0270] | 47% of 268 |
| Paris | zero-shot, city norm | 0.8413 ± 0.0014 | 0.8354 ± 0.0069 | +0.0058 | +0.0122 [+0.0065, +0.0156] | -0.0857 [-0.1005, -0.0622] | 86% of 135 |
| Paris | zero-shot, Columbus norm | 0.8588 ± 0.0007 | 0.8577 ± 0.0014 | +0.0011 | +0.0018 [-0.0006, +0.0040] | -0.0138 [-0.0267, -0.0013] | 66% of 135 |
| Paris | fine-tuned | 0.8670 ± 0.0003 | 0.8674 ± 0.0005 | -0.0004 | +0.0008 [-0.0009, +0.0023] | -0.0049 [-0.0153, +0.0050] | 55% of 135 |
| Xi'an | zero-shot, city norm | 0.8771 ± 0.0008 | 0.8791 ± 0.0007 | -0.0021 | +0.0006 [-0.0015, +0.0020] | +0.0064 [+0.0004, +0.0129] | 47% of 205 |
| Xi'an | zero-shot, Columbus norm | 0.8771 ± 0.0007 | 0.8794 ± 0.0006 | -0.0023 | +0.0003 [-0.0016, +0.0017] | +0.0019 [-0.0035, +0.0078] | 44% of 205 |
| Xi'an | fine-tuned | 0.8841 ± 0.0014 | 0.8849 ± 0.0001 | -0.0008 | +0.0009 [-0.0003, +0.0021] | +0.0065 [+0.0016, +0.0111] | 51% of 205 |

