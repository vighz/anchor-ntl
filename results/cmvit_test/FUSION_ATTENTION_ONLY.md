# Attention-only fusion vs the ANCHOR lineage and CMViT (Columbus, CMViT's test)

| model | R²_COD | RMSE | MAE | Bias | wins vs CMViT |
|---|---|---|---|---|---|
| ANCHOR, attention-only fusion (new) | 0.8537 ± 0.0011 | 6.234 ± 0.006 | 1.998 ± 0.008 | -0.081 ± 0.074 | 70.3 % |
| ANCHOR (main), clean-trainer retrain | 0.8534 ± 0.0004 | 6.231 ± 0.006 | 1.994 ± 0.008 | -0.094 ± 0.071 | 70.1 % |
| ANCHOR (main), published checkpoints | 0.8540 ± 0.0004 | 6.219 ± 0.005 | 1.995 ± 0.011 | -0.084 ± 0.069 | 71.0 % |
| retrieval + linear loss (before simplification) | 0.8529 ± 0.0001 | 6.238 ± 0.009 | 2.000 ± 0.005 | -0.046 ± 0.032 | 69.0 % |
| retrieval K=32 only | 0.8517 ± 0.0006 | 6.294 ± 0.018 | 1.989 ± 0.003 | -0.166 ± 0.010 | 64.0 % |
| ANCHOR-200 (attention fusion, no retrieval; previous best) | 0.8445 ± 0.0005 | 6.466 ± 0.021 | 2.053 ± 0.010 | -0.246 ± 0.017 | 41.4 % |
| CMViT-924 (published) | 0.8447 | 6.421 | 2.268 | 0.096 | — |

## Paired, per case and within seed (attention-only minus reference)

| reference | seed | median ΔR²_COD | median ΔRMSE | attention-only wins |
|---|---|---|---|---|
| ANCHOR (main), clean-trainer retrain | 0 | -0.0003 | +0.005 | 47.3 % |
| ANCHOR (main), clean-trainer retrain | 1 | -0.0005 | +0.010 | 43.9 % |
| ANCHOR (main), clean-trainer retrain | 2 | +0.0002 | -0.005 | 52.9 % |
| ANCHOR (main), published checkpoints | 0 | -0.0000 | +0.001 | 49.7 % |
| ANCHOR (main), published checkpoints | 1 | -0.0009 | +0.017 | 39.5 % |
| ANCHOR (main), published checkpoints | 2 | -0.0007 | +0.015 | 42.5 % |
