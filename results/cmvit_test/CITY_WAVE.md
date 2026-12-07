# No-f_p and p30-only-query models in CMViT's cities (zero-shot and fine-tuned)

The no-f_p and p30-only-query models (attention-only fusion) in CMViT's other cities: zero-shot from the Columbus checkpoints in all five track-A cities, and fine-tuned (200 epochs, lr 2e-5, from each Columbus seed) in the three cities CMViT released fine-tunes for (Phoenix, Paris, Xi'an). Test = each city's CMViT test scenes x 50 CMViT masks, R2 = COD. Cells: median over cases, mean +/- sd over seeds. Paired deltas are per case, within seed (single-run references are paired with every seed).

## Summary: median R²_COD (mean over seeds)

| model | Columbus | Phoenix | Paris | Xi'an | DFW | Cairo |
|---|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 0.8540 | 0.8575 | 0.8489 | 0.8661 | 0.7670 | 0.8352 |
| no f_p, zero-shot | 0.8478 | 0.8489 | 0.8293 | 0.8510 | 0.7348 | 0.8107 |
| p30-only query, zero-shot | 0.8508 | 0.8395 | 0.8369 | 0.8578 | 0.6989 | 0.7996 |
| no f_p, fine-tuned | — | 0.8665 | 0.8515 | 0.8729 | — | — |
| p30-only query, fine-tuned | — | 0.8677 | 0.8546 | 0.8775 | — | — |
| CMViT-924, city norm | 0.8447 | 0.8587 | 0.8260 | 0.8586 | 0.8131 | 0.8496 |
| CMViT fine-tuned (ckpt-999) | — | 0.8672 | 0.8451 | 0.8735 | — | — |
| NASA-30 (shipped Last_30) | — | 0.8590 | 0.8028 | 0.8504 | 0.8123 | 0.8357 |

## Columbus

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main) | 3 | 0.8540 ± 0.0004 | 6.219 ± 0.005 | 1.995 ± 0.011 | -0.084 ± 0.069 |
| no f_p (trained here) | 3 | 0.8478 ± 0.0003 | 6.348 ± 0.007 | 2.004 ± 0.003 | -0.174 ± 0.017 |
| p30-only query (trained here) | 3 | 0.8508 ± 0.0018 | 6.284 ± 0.014 | 2.006 ± 0.009 | -0.066 ± 0.047 |
| CMViT-924 | 1 | 0.8447 | 6.421 | 2.268 | 0.096 |

## Phoenix

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 3 | 0.8575 ± 0.0015 | 9.942 ± 0.056 | 4.002 ± 0.069 | 0.193 ± 0.439 |
| no f_p, zero-shot | 3 | 0.8489 ± 0.0066 | 10.244 ± 0.192 | 4.125 ± 0.158 | 0.495 ± 0.634 |
| p30-only query, zero-shot | 3 | 0.8395 ± 0.0096 | 10.524 ± 0.329 | 4.332 ± 0.306 | 0.893 ± 1.189 |
| no f_p, fine-tuned | 3 | 0.8665 ± 0.0002 | 9.639 ± 0.013 | 3.775 ± 0.009 | -0.154 ± 0.113 |
| p30-only query, fine-tuned | 3 | 0.8677 ± 0.0003 | 9.582 ± 0.008 | 3.758 ± 0.006 | -0.092 ± 0.032 |
| CMViT-924, city norm | 1 | 0.8587 | 9.910 | 4.328 | 0.639 |
| CMViT-924, Columbus norm | 1 | 0.8358 | 10.670 | 4.899 | 1.489 |
| CMViT fine-tuned (ckpt-999) | 1 | 0.8672 | 9.611 | 4.019 | 0.526 |
| NASA-30 (shipped Last_30) | 1 | 0.8590 | 9.808 | 4.010 | 0.103 |
| Prior alone (strict p30) | 1 | 0.8567 | 9.922 | 3.950 | -0.622 |

| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|
| no f_p, zero-shot | ANCHOR (main), zero-shot | -0.0048, -0.0105, -0.0058 | -0.0070 | +0.225 | 21.9 % |
| no f_p, zero-shot | CMViT-924, city norm | -0.0045, -0.0118, -0.0046 | -0.0070 | +0.224 | 25.3 % |
| no f_p, fine-tuned | no f_p, zero-shot | +0.0113, +0.0195, +0.0117 | +0.0141 | -0.468 | 94.7 % |
| no f_p, fine-tuned | CMViT fine-tuned (ckpt-999) | -0.0013, -0.0009, -0.0011 | -0.0011 | +0.039 | 38.7 % |
| no f_p, fine-tuned | ANCHOR (main), zero-shot | +0.0051, +0.0071, +0.0052 | +0.0058 | -0.200 | 80.4 % |
| p30-only query, zero-shot | ANCHOR (main), zero-shot | -0.0070, -0.0190, -0.0165 | -0.0142 | +0.455 | 10.2 % |
| p30-only query, zero-shot | CMViT-924, city norm | -0.0051, -0.0186, -0.0133 | -0.0123 | +0.398 | 19.2 % |
| p30-only query, fine-tuned | p30-only query, zero-shot | +0.0143, +0.0276, +0.0228 | +0.0216 | -0.705 | 97.1 % |
| p30-only query, fine-tuned | CMViT fine-tuned (ckpt-999) | +0.0005, +0.0001, +0.0003 | +0.0003 | -0.011 | 53.2 % |
| p30-only query, fine-tuned | ANCHOR (main), zero-shot | +0.0069, +0.0082, +0.0069 | +0.0073 | -0.254 | 87.3 % |

## Paris

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 3 | 0.8489 ± 0.0042 | 6.815 ± 0.066 | 2.648 ± 0.010 | -0.435 ± 0.148 |
| no f_p, zero-shot | 3 | 0.8293 ± 0.0024 | 7.424 ± 0.107 | 2.857 ± 0.008 | -0.174 ± 0.164 |
| p30-only query, zero-shot | 3 | 0.8369 ± 0.0055 | 7.061 ± 0.120 | 2.720 ± 0.003 | -0.297 ± 0.240 |
| no f_p, fine-tuned | 3 | 0.8515 ± 0.0022 | 6.701 ± 0.025 | 2.605 ± 0.008 | -0.388 ± 0.046 |
| p30-only query, fine-tuned | 3 | 0.8546 ± 0.0030 | 6.603 ± 0.044 | 2.548 ± 0.007 | -0.333 ± 0.098 |
| CMViT-924, city norm | 1 | 0.8260 | 7.051 | 3.312 | 0.523 |
| CMViT-924, Columbus norm | 1 | 0.8287 | 7.126 | 3.134 | 0.112 |
| CMViT fine-tuned (ckpt-999) | 1 | 0.8451 | 6.747 | 2.912 | 0.354 |
| NASA-30 (shipped Last_30) | 1 | 0.8028 | 7.635 | 3.125 | -0.098 |
| Prior alone (strict p30) | 1 | 0.7942 | 7.721 | 3.091 | -0.878 |

| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|
| no f_p, zero-shot | ANCHOR (main), zero-shot | -0.0082, -0.0084, -0.0119 | -0.0095 | +0.204 | 27.6 % |
| no f_p, zero-shot | CMViT-924, city norm | -0.0071, -0.0027, -0.0036 | -0.0045 | +0.101 | 43.1 % |
| no f_p, fine-tuned | no f_p, zero-shot | +0.0170, +0.0143, +0.0130 | +0.0148 | -0.320 | 85.2 % |
| no f_p, fine-tuned | CMViT fine-tuned (ckpt-999) | +0.0001, +0.0021, -0.0001 | +0.0007 | -0.015 | 51.7 % |
| no f_p, fine-tuned | ANCHOR (main), zero-shot | +0.0055, +0.0048, -0.0003 | +0.0033 | -0.068 | 59.0 % |
| p30-only query, zero-shot | ANCHOR (main), zero-shot | -0.0112, -0.0085, -0.0105 | -0.0101 | +0.209 | 13.5 % |
| p30-only query, zero-shot | CMViT-924, city norm | -0.0038, +0.0030, +0.0024 | +0.0005 | -0.013 | 50.9 % |
| p30-only query, fine-tuned | p30-only query, zero-shot | +0.0217, +0.0131, +0.0147 | +0.0165 | -0.346 | 88.1 % |
| p30-only query, fine-tuned | CMViT fine-tuned (ckpt-999) | +0.0015, -0.0009, +0.0024 | +0.0010 | -0.022 | 52.4 % |
| p30-only query, fine-tuned | ANCHOR (main), zero-shot | +0.0104, +0.0048, +0.0045 | +0.0065 | -0.139 | 68.7 % |

## Xi'an

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 3 | 0.8661 ± 0.0042 | 6.829 ± 0.105 | 2.317 ± 0.007 | -0.480 ± 0.242 |
| no f_p, zero-shot | 3 | 0.8510 ± 0.0005 | 7.111 ± 0.033 | 2.456 ± 0.009 | -0.240 ± 0.153 |
| p30-only query, zero-shot | 3 | 0.8578 ± 0.0058 | 7.041 ± 0.129 | 2.383 ± 0.027 | -0.291 ± 0.470 |
| no f_p, fine-tuned | 3 | 0.8729 ± 0.0010 | 6.596 ± 0.003 | 2.267 ± 0.006 | -0.094 ± 0.036 |
| p30-only query, fine-tuned | 3 | 0.8775 ± 0.0007 | 6.568 ± 0.006 | 2.238 ± 0.004 | -0.085 ± 0.034 |
| CMViT-924, city norm | 1 | 0.8586 | 7.031 | 2.727 | 0.082 |
| CMViT-924, Columbus norm | 1 | 0.8590 | 7.019 | 2.725 | 0.157 |
| CMViT fine-tuned (ckpt-999) | 1 | 0.8735 | 6.581 | 2.430 | 0.280 |
| NASA-30 (shipped Last_30) | 1 | 0.8504 | 7.054 | 2.563 | -0.113 |
| Prior alone (strict p30) | 1 | 0.8484 | 7.116 | 2.532 | -0.737 |

| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|
| no f_p, zero-shot | ANCHOR (main), zero-shot | -0.0050, -0.0104, -0.0098 | -0.0084 | +0.201 | 26.6 % |
| no f_p, zero-shot | CMViT-924, city norm | -0.0049, -0.0030, -0.0030 | -0.0037 | +0.082 | 42.7 % |
| no f_p, fine-tuned | no f_p, zero-shot | +0.0176, +0.0152, +0.0153 | +0.0160 | -0.382 | 93.5 % |
| no f_p, fine-tuned | CMViT fine-tuned (ckpt-999) | -0.0011, -0.0013, -0.0016 | -0.0013 | +0.033 | 42.7 % |
| no f_p, fine-tuned | ANCHOR (main), zero-shot | +0.0079, +0.0015, +0.0019 | +0.0038 | -0.093 | 61.3 % |
| p30-only query, zero-shot | ANCHOR (main), zero-shot | -0.0079, -0.0058, -0.0065 | -0.0068 | +0.160 | 22.3 % |
| p30-only query, zero-shot | CMViT-924, city norm | -0.0031, +0.0040, +0.0043 | +0.0017 | -0.044 | 55.7 % |
| p30-only query, fine-tuned | p30-only query, zero-shot | +0.0200, +0.0108, +0.0118 | +0.0142 | -0.343 | 93.3 % |
| p30-only query, fine-tuned | CMViT fine-tuned (ckpt-999) | +0.0013, +0.0008, +0.0015 | +0.0012 | -0.031 | 56.6 % |
| p30-only query, fine-tuned | ANCHOR (main), zero-shot | +0.0109, +0.0038, +0.0049 | +0.0065 | -0.159 | 75.1 % |

## DFW

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 3 | 0.7670 ± 0.0147 | 17.632 ± 0.570 | 9.893 ± 0.349 | 5.163 ± 0.797 |
| no f_p, zero-shot | 3 | 0.7348 ± 0.0400 | 19.039 ± 1.323 | 10.317 ± 0.900 | 5.424 ± 1.697 |
| p30-only query, zero-shot | 3 | 0.6989 ± 0.0692 | 19.982 ± 2.170 | 11.710 ± 1.192 | 7.439 ± 2.009 |
| CMViT-924, city norm | 1 | 0.8131 | 15.917 | 8.901 | 2.360 |
| CMViT-924, Columbus norm | 1 | 0.5805 | 23.377 | 13.747 | 10.229 |
| NASA-30 (shipped Last_30) | 1 | 0.8123 | 15.950 | 8.289 | 0.093 |
| Prior alone (strict p30) | 1 | 0.8044 | 16.236 | 8.156 | -1.851 |

| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|
| no f_p, zero-shot | ANCHOR (main), zero-shot | +0.0045, -0.0720, -0.0030 | -0.0235 | +0.854 | 36.3 % |
| no f_p, zero-shot | CMViT-924, city norm | -0.0327, -0.1033, -0.0599 | -0.0653 | +2.520 | 8.7 % |
| p30-only query, zero-shot | ANCHOR (main), zero-shot | -0.0340, -0.0359, -0.1191 | -0.0630 | +2.112 | 11.8 % |
| p30-only query, zero-shot | CMViT-924, city norm | -0.0691, -0.0577, -0.1768 | -0.1012 | +3.664 | 5.0 % |

## Cairo

| model | seeds | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| ANCHOR (main), zero-shot | 3 | 0.8352 ± 0.0169 | 13.726 ± 0.693 | 6.106 ± 0.318 | 2.462 ± 0.646 |
| no f_p, zero-shot | 3 | 0.8107 ± 0.0136 | 14.737 ± 0.502 | 6.371 ± 0.313 | 2.560 ± 0.684 |
| p30-only query, zero-shot | 3 | 0.7996 ± 0.0383 | 15.082 ± 1.395 | 7.011 ± 0.817 | 3.720 ± 1.389 |
| CMViT-924, city norm | 1 | 0.8496 | 12.917 | 5.887 | 0.638 |
| CMViT-924, Columbus norm | 1 | 0.7695 | 16.208 | 7.717 | 4.491 |
| NASA-30 (shipped Last_30) | 1 | 0.8357 | 13.404 | 6.080 | 0.196 |
| Prior alone (strict p30) | 1 | 0.8349 | 13.486 | 5.876 | -0.990 |

| arm | reference | ΔR²_COD per seed | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|
| no f_p, zero-shot | ANCHOR (main), zero-shot | -0.0174, -0.0291, -0.0028 | -0.0164 | +0.654 | 27.4 % |
| no f_p, zero-shot | CMViT-924, city norm | -0.0189, -0.0410, -0.0233 | -0.0277 | +1.126 | 17.2 % |
| p30-only query, zero-shot | ANCHOR (main), zero-shot | -0.0102, -0.0333, -0.0447 | -0.0294 | +1.095 | 11.0 % |
| p30-only query, zero-shot | CMViT-924, city norm | -0.0078, -0.0354, -0.0703 | -0.0378 | +1.483 | 21.3 % |
