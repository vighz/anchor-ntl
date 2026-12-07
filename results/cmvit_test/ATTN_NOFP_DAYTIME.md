# Attention-only fusion without f_p, and daytime layers (Columbus, CMViT's test)

| model | seeds | R²_COD | RMSE | MAE | Bias | wins vs CMViT |
|---|---|---|---|---|---|---|
| attention-only ANCHOR (f_p, 5 features) | 3 | 0.8537 ± 0.0011 | 6.234 ± 0.006 | 1.998 ± 0.008 | -0.081 ± 0.074 | 70.3 % |
| attention-only, query = p30 only | 3 | 0.8508 ± 0.0018 | 6.284 ± 0.014 | 2.006 ± 0.009 | -0.066 ± 0.047 | 61.2 % |
| attention-only, no f_p | 3 | 0.8478 ± 0.0003 | 6.348 ± 0.007 | 2.004 ± 0.003 | -0.174 ± 0.017 | 51.3 % |
| no f_p + NDVI in the query | 3 | 0.8476 ± 0.0009 | 6.334 ± 0.008 | 2.006 ± 0.003 | -0.125 ± 0.012 | 52.3 % |
| no f_p + AlphaEarth-16 in the query | 3 | 0.8486 ± 0.0013 | 6.330 ± 0.020 | 1.998 ± 0.010 | -0.163 ± 0.071 | 54.9 % |
| no f_p + NDVI in encoder 2 | 3 | 0.8470 ± 0.0010 | 6.350 ± 0.025 | 2.012 ± 0.002 | -0.096 ± 0.007 | 49.0 % |
| no f_p + AlphaEarth-16 in encoder 2 | 3 | 0.8481 ± 0.0007 | 6.331 ± 0.007 | 2.013 ± 0.002 | -0.062 ± 0.005 | 53.3 % |
| ANCHOR (main), published checkpoints | 3 | 0.8540 ± 0.0004 | 6.219 ± 0.005 | 1.995 ± 0.011 | -0.084 ± 0.069 | 71.0 % |
| CMViT-924 (published) | 1 | 0.8447 | 6.421 | 2.268 | 0.096 | — |

## Paired, per case and within seed (arm minus reference)

| arm | reference | seed 0 | seed 1 | seed 2 | mean ΔR²_COD | mean ΔRMSE | arm wins |
|---|---|---|---|---|---|---|---|
| attention-only, query = p30 only | attention-only ANCHOR (f_p, 5 features) | -0.0023 | -0.0021 | -0.0014 | -0.0019 | +0.039 | 33.5 % |
| attention-only, no f_p | attention-only ANCHOR (f_p, 5 features) | -0.0043 | -0.0041 | -0.0042 | -0.0042 | +0.085 | 25.5 % |
| no f_p + NDVI in the query | attention-only, no f_p | +0.0006 | +0.0006 | +0.0008 | +0.0007 | -0.014 | 57.8 % |
| no f_p + AlphaEarth-16 in the query | attention-only, no f_p | +0.0012 | +0.0006 | +0.0008 | +0.0009 | -0.018 | 59.6 % |
| no f_p + NDVI in encoder 2 | attention-only, no f_p | +0.0003 | -0.0002 | -0.0004 | -0.0001 | +0.002 | 49.4 % |
| no f_p + AlphaEarth-16 in encoder 2 | attention-only, no f_p | +0.0004 | +0.0010 | +0.0003 | +0.0006 | -0.012 | 56.8 % |

## Uncertainty (night-clustered bootstrap, 1,000 resamples of the 171 nights, seeds averaged)

| arm | reference | mean of per-seed median ΔR²_COD | 95 % CI |
|---|---|---|---|
| query = p30 only | attention-only ANCHOR | -0.0019 | [-0.0023, -0.0016] |
| no f_p | attention-only ANCHOR | -0.0042 | [-0.0047, -0.0036] |
| no f_p + NDVI in the query | no f_p | +0.0007 | [+0.0005, +0.0009] |
| no f_p + AlphaEarth-16 in the query | no f_p | +0.0009 | [+0.0007, +0.0011] |
| no f_p + NDVI in encoder 2 | no f_p | -0.0001 | [-0.0003, +0.0002] |
| no f_p + AlphaEarth-16 in encoder 2 | no f_p | +0.0006 | [+0.0004, +0.0008] |

The interval covers night-to-night variation only; seed-to-seed variation of a model's median
(sd 0.0003-0.0018) is of the same size, which is why the per-seed signs are also reported.

Best validation loss (mean of 3 seeds): ANCHOR clean 0.005316, attention-only p30 query
0.005372, no f_p 0.005535; daytime arms 0.005445 (AlphaEarth query), 0.005488 (NDVI query),
0.005519 (AlphaEarth E2), 0.005526 (NDVI E2).

## Reading

* f_p is not redundant with the retrieval read. Removing it costs -0.0042 (every seed, CI
  excludes 0); keeping only p30 recovers about half (-0.0019). The pixel's own local texture
  (3x3 mean / sd, gradient, p_std30) carries information the 32 neighbour tokens do not.
* The daytime layers do help a no-f_p model, and only where they reach the pixel directly:
  AlphaEarth-16 in the query +0.0009, NDVI in the query +0.0007 (both positive on every seed),
  AlphaEarth in E2 +0.0006, NDVI in E2 null. The best of them recovers about a fifth of what
  f_p is worth; every no-f_p arm stays 0.005 below ANCHOR.
