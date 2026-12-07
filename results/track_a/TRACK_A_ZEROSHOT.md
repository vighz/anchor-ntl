# Track A zero-shot — the CMViT paper's protocol in all six cities

Every model is trained on **Columbus only**. Test = each city's CMViT test scenes (after the CMViT training cut-off) × 50 CMViT cloud masks; truth = finite radiance in masked patches; R² = COD. ANCHOR = `p30_ep200_retr32lin_simple__attention` (3 seeds, mean ± sd of per-seed medians). CMViT-924 'city norm' = city-specific mean/std (reproduces the manuscript's Table 4); 'Columbus norm' = the publication code's default.

| city | method | R²_COD | RMSE | MAE | Bias |
|---|---|---|---|---|---|
| columbus | ANCHOR (main, retrieval) | 0.8540 ± 0.0004 | 6.219 ± 0.005 | 1.995 ± 0.011 | -0.084 ± 0.069 |
| columbus | ANCHOR-200 (previous) | 0.8445 ± 0.0005 | 6.466 ± 0.021 | 2.053 ± 0.010 | -0.246 ± 0.017 |
| columbus | CMViT-924, city norm (= Columbus) | 0.8447 | 6.421 | 2.268 | 0.096 |
| columbus | CMViT-924, Columbus norm | 0.8447 | 6.421 | 2.268 | 0.096 |
| columbus | NASA-30 (shipped Last_30) | 0.8130 | 6.990 | 2.319 | 0.196 |
| columbus | Prior alone (strict p30) | 0.8181 | 6.970 | 2.258 | -0.277 |
| phoenix | ANCHOR + city norm (dist match) | 0.8454 ± 0.0008 | 10.313 ± 0.024 | 4.011 ± 0.013 | -1.445 ± 0.113 |
| phoenix | ANCHOR (main, retrieval) | 0.8575 ± 0.0015 | 9.942 ± 0.056 | 4.002 ± 0.069 | 0.193 ± 0.439 |
| phoenix | ANCHOR-200 (previous) | 0.7558 ± 0.0654 | 12.745 ± 1.774 | 5.613 ± 0.978 | 2.483 ± 2.925 |
| phoenix | CMViT-924, city norm | 0.8587 | 9.910 | 4.328 | 0.639 |
| phoenix | CMViT-924, Columbus norm | 0.8358 | 10.670 | 4.899 | 1.489 |
| phoenix | NASA-30 (shipped Last_30) | 0.8590 | 9.808 | 4.010 | 0.103 |
| phoenix | Prior alone (strict p30) | 0.8567 | 9.922 | 3.950 | -0.622 |
| dfw | ANCHOR + city norm (dist match) | 0.7911 ± 0.0067 | 16.783 ± 0.227 | 8.339 ± 0.114 | -3.395 ± 0.338 |
| dfw | ANCHOR (main, retrieval) | 0.7670 ± 0.0147 | 17.632 ± 0.570 | 9.893 ± 0.349 | 5.163 ± 0.797 |
| dfw | ANCHOR-200 (previous) | 0.3693 ± 0.3439 | 28.038 ± 7.296 | 20.031 ± 5.772 | 15.640 ± 8.718 |
| dfw | CMViT-924, city norm | 0.8131 | 15.917 | 8.901 | 2.360 |
| dfw | CMViT-924, Columbus norm | 0.5805 | 23.377 | 13.747 | 10.229 |
| dfw | NASA-30 (shipped Last_30) | 0.8123 | 15.950 | 8.289 | 0.093 |
| dfw | Prior alone (strict p30) | 0.8044 | 16.236 | 8.156 | -1.851 |
| cairo | ANCHOR + city norm (dist match) | 0.8417 ± 0.0038 | 13.235 ± 0.114 | 5.349 ± 0.053 | -1.941 ± 0.159 |
| cairo | ANCHOR (main, retrieval) | 0.8352 ± 0.0169 | 13.726 ± 0.693 | 6.106 ± 0.318 | 2.462 ± 0.646 |
| cairo | ANCHOR-200 (previous) | 0.5346 ± 0.2084 | 22.782 ± 5.770 | 12.808 ± 3.382 | 10.993 ± 4.686 |
| cairo | CMViT-924, city norm | 0.8496 | 12.917 | 5.887 | 0.638 |
| cairo | CMViT-924, Columbus norm | 0.7695 | 16.208 | 7.717 | 4.491 |
| cairo | NASA-30 (shipped Last_30) | 0.8357 | 13.404 | 6.080 | 0.196 |
| cairo | Prior alone (strict p30) | 0.8349 | 13.486 | 5.876 | -0.990 |
| paris | ANCHOR + city norm (dist match) | 0.7728 ± 0.0231 | 8.249 ± 0.408 | 3.090 ± 0.156 | -1.811 ± 0.289 |
| paris | ANCHOR (main, retrieval) | 0.8489 ± 0.0042 | 6.815 ± 0.066 | 2.648 ± 0.010 | -0.435 ± 0.148 |
| paris | ANCHOR-200 (previous) | 0.8106 ± 0.0018 | 7.490 ± 0.063 | 2.953 ± 0.075 | -0.687 ± 0.331 |
| paris | CMViT-924, city norm | 0.8260 | 7.051 | 3.312 | 0.523 |
| paris | CMViT-924, Columbus norm | 0.8287 | 7.126 | 3.134 | 0.112 |
| paris | NASA-30 (shipped Last_30) | 0.8028 | 7.635 | 3.125 | -0.098 |
| paris | Prior alone (strict p30) | 0.7942 | 7.721 | 3.091 | -0.878 |
| xian | ANCHOR + city norm (dist match) | 0.8661 ± 0.0044 | 6.824 ± 0.100 | 2.323 ± 0.009 | -0.475 ± 0.242 |
| xian | ANCHOR (main, retrieval) | 0.8661 ± 0.0042 | 6.829 ± 0.105 | 2.317 ± 0.007 | -0.480 ± 0.242 |
| xian | ANCHOR-200 (previous) | 0.8329 ± 0.0104 | 7.465 ± 0.202 | 2.669 ± 0.117 | -0.391 ± 0.300 |
| xian | CMViT-924, city norm | 0.8586 | 7.031 | 2.727 | 0.082 |
| xian | CMViT-924, Columbus norm | 0.8590 | 7.019 | 2.725 | 0.157 |
| xian | NASA-30 (shipped Last_30) | 0.8504 | 7.054 | 2.563 | -0.113 |
| xian | Prior alone (strict p30) | 0.8484 | 7.116 | 2.532 | -0.737 |

## ANCHOR vs CMViT-924 (city norm), paired per instance

| city | ANCHOR row | instances | median ΔR²_COD (mean ± sd over seeds) | median ΔRMSE | ANCHOR wins (mean, min–max over seeds) |
|---|---|---|---|---|---|
| columbus | ANCHOR | 8550 | +0.0053 ± 0.0003 | -0.110 | 71.0 % (69.1–73.1) |
| phoenix | ANCHOR | 14150 | +0.0014 ± 0.0010 | -0.048 | 56.9 % (51.4–60.0) |
| phoenix | ANCHOR + city norm | 14150 | -0.0083 ± 0.0004 | +0.272 | 30.8 % (30.2–31.6) |
| dfw | ANCHOR | 10500 | -0.0367 ± 0.0145 | +1.448 | 16.5 % (12.6–19.8) |
| dfw | ANCHOR + city norm | 10500 | -0.0117 ± 0.0049 | +0.470 | 34.3 % (30.8–40.5) |
| cairo | ANCHOR | 13400 | -0.0062 ± 0.0107 | +0.254 | 43.7 % (30.5–55.3) |
| cairo | ANCHOR + city norm | 13400 | -0.0029 ± 0.0017 | +0.126 | 45.3 % (43.0–47.7) |
| paris | ANCHOR | 6750 | +0.0108 ± 0.0026 | -0.235 | 65.8 % (58.8–73.7) |
| paris | ANCHOR + city norm | 6750 | -0.0563 ± 0.0219 | +1.070 | 26.1 % (20.7–31.5) |
| xian | ANCHOR | 10250 | +0.0095 ± 0.0032 | -0.235 | 70.2 % (60.9–75.9) |
| xian | ANCHOR + city norm | 10250 | +0.0096 ± 0.0031 | -0.237 | 70.5 % (61.3–76.6) |
