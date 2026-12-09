# anchor-ntl

**ANCHOR** (Attention over neighbours conditioned on a historical reference) fills cloud gaps in
NASA's daily VIIRS Black Marble nighttime lights (VNP46A2). It predicts every cloud-hidden pixel of
a night as a learned correction to that pixel's **P30**, the mean of its last 30 clear observations
strictly before the night, computed from tonight's visible pixels, the six previous nights, the
P30 map and the hidden pixel's 32 nearest visible neighbours. With 33,843 trainable parameters
(CMViT has 39,812) it reaches a median R² of 0.8560 ± 0.0007 on CMViT's own Columbus test
(171 nights x 50 cloud masks), against 0.8447 for CMViT's released checkpoint. This repository
holds the paper's code, its 36 trained checkpoints, the frozen benchmarks and the per-case scores,
from which the Columbus headline tables can be recomputed on a CPU without downloading any data.

> **Reviewers:** start with [docs/REVIEWERS.md](docs/REVIEWERS.md). It has checks that need
> neither a GPU nor the data (about five minutes), a map from each table and claim in the paper
> to the files and commands behind it, and full re-scoring and re-training instructions.

## Install

Python 3.11. The release was checked with 3.11.13. The Columbus checkpoints were trained with
Python 3.10.19 and torch 2.8.0, the city fine-tunes with Python 3.11.13 and torch 2.5.1; exact pins
of both environments are in `requirements-columbus.txt` and `requirements-cities.txt`.

```bash
git clone https://github.com/vighz/anchor-ntl.git && cd anchor-ntl
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1
```

## Reproduce the headline tables (CPU, no data)

```bash
python ANCHOR_improved/scripts/paper_headline.py --check
python -m tests.test_paper_release
```

`paper_headline.py --check` recomputes the Benchmark A and B rows of ANCHOR, the same-input
variant, CMViT-924 and the NASA composite, and their paired bootstrap intervals, from the per-case
scores shipped in `results/`. It compares every number with the paper's generated tables
(`results/paper/tables/`), prints `all equal` or the number of mismatches, and exits 1 on any
mismatch. `tests/test_paper_release.py` runs seven checks: checkpoint manifest, config hashes,
config resolution, code provenance (Python 3.11 only), strict loading of every checkpoint (needs
the data; skipped without it), the headline numbers, and the per-case files.

## GPU spot check (needs the Columbus data)

```bash
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test --limit 2 --compare
```

This scores the first two test nights (2 x 50 masks = 100 cases) with a released checkpoint and
compares every case with the paper's per-case file,
`results/paper/columbus/S20E2s_seed42_full/metrics_test.csv`. It prints the largest difference per
metric and exits 0 when all are below 1e-4; on our machines they are at most 2e-6, the rounding of
the stored file. It takes about 3 minutes on one RTX 4090. Without `--limit 2` it scores all 8,550
cases (about 25 minutes on a V100).

## Data download

The derived arrays (input fields, priors, quality flags; about 24 GB, of which Columbus alone is
3.3 GB) are not in git. They will be archived with the weights in a Zenodo record (DOI to be
added). [docs/DATA.md](docs/DATA.md) lists the archives, where each one unpacks, and how to check
its checksums.

To rebuild them from NASA's raw VNP46A2 tiles instead, use the CMViT team's download script. It
needs a free NASA Earthdata Login and reads it **only** from the environment variables
`EARTHDATA_USER` and `EARTHDATA_PASS`. No credential is stored in this repository, and nothing
else in it asks for one:

```bash
export EARTHDATA_USER=<your Earthdata username>     # free account at https://urs.earthdata.nasa.gov
export EARTHDATA_PASS=<your Earthdata password>
Rscript "third_party/cmvit/download/Download Template.R"
```

Set `<TMP_DIR>`, `<NTL_ROOT>` and the city in the script first, then point `configs/global.yaml`
at the downloaded GeoTIFFs and run the builders listed in docs/DATA.md. Never commit a `.netrc`,
`.Renviron` or token file (`.gitignore` blocks the usual names).

## Full scoring and training

With the data unpacked into this folder:

```bash
# Benchmark A for one released checkpoint (8,550 cases, about 25 min on a V100), written to ANCHOR_improved/runs/
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test
# Benchmark B, zero-shot cities, a city fine-tune
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split trackb
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --geography --norm city
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_FT_paris_seed42_full --split test

# train ANCHOR from scratch (800 epochs, about 10 h on one V100)
python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/small/S20E2s.yaml --seed 42 --run-mode full --score-test
```

## Results

Columbus, Ohio. **Benchmark A** is CMViT's own test: 171 nights x 50 frozen cloud masks at
75 % = 8,550 cases. **Benchmark B** uses real cloud shapes transplanted onto clear nights:
81 nights x 35 masks = 2,835 cases. Values are medians over cases. Rows with three seeds give
mean ± sd of the per-seed medians. R² is the coefficient of determination 1 − SSE/SST on the
hidden pixels; MAE, RMSE and bias are in nW cm⁻² sr⁻¹.

| method | A: R² | A: MAE | A: RMSE | A: bias | B: R² | B: MAE | B ≥ 80 % missing: R² | B ≥ 80 %: MAE |
|---|---|---|---|---|---|---|---|---|
| NASA temporal composite (Last_30) | 0.8130 | 2.319 | 6.990 | +0.196 | 0.8115 | 2.165 | 0.8204 | 2.346 |
| CRYSTAL, as published ¹ | 0.8230 | 2.243 | 6.965 | −0.123 | 0.8158 | 2.087 | 0.8235 | 2.276 |
| Hao et al. 2023, as published ¹ | 0.7835 | 2.445 | 7.541 | −0.106 | 0.7845 | 2.260 | 0.8000 | 2.528 |
| Senseiver, retrained under our protocol | 0.7684 ± 0.0038 | 2.417 | 7.700 | −0.587 | 0.7314 | 2.401 | 0.7068 | 2.805 |
| CMViT, released checkpoint 924 | 0.8447 | 2.268 | 6.421 | +0.096 | 0.8144 | 2.425 | 0.7559 | 4.992 |
| **ANCHOR** | **0.8560 ± 0.0007** | **1.962** | 6.180 | −0.089 | 0.8387 ± 0.0011 | 1.889 | 0.8398 ± 0.0043 | 2.134 |
| ANCHOR, same input as CMViT (shipped Last_30) ² | 0.8573 ± 0.0005 | 1.960 | 6.124 | −0.065 | 0.8416 ± 0.0011 | 1.879 | 0.8407 ± 0.0030 | 2.127 |

¹ Uses nights after the target night (CRYSTAL: calendar-year stack; Hao: t+1 … t+4).
Coverage below 100 % (CRYSTAL 99.96 %, Hao 97.29 % on A); each method is scored on the pixels
it fills.
² The same network trained with CMViT's own second input, NASA's 30-observation composite, in
place of P30. It answers whether ANCHOR's advantage over CMViT comes from the prior: it does
not. The two ANCHOR rows are on par; no claim is made that one input is better.

**Paired against CMViT-924.** Per night, scores are averaged over masks (and seeds). The 95 %
interval is a 7-night moving-block bootstrap.

| comparison | Benchmark A ΔR² | nights won | B ΔR² | B ≥ 80 % ΔR² |
|---|---|---|---|---|
| ANCHOR − CMViT | +0.0135 [+0.0091, +0.0180] | 88 % of 171 | +0.0364 [+0.0269, +0.0463] | +0.0801 [+0.0626, +0.1023] |
| same-input ANCHOR − CMViT | +0.0145 [+0.0102, +0.0192] | 87 % of 171 | +0.0391 [+0.0304, +0.0489] | +0.0798 [+0.0631, +0.1025] |

**Other cities** (Benchmark A protocol, each city's full test set x 50 masks; median R²).
"Zero-shot" uses the Columbus weights. "City norm" refits the input standardisation on the
city's training split, which is CMViT's protocol; "Columbus norm" keeps Columbus statistics.
CMViT's manuscript has fine-tuned weights for Phoenix, Paris and Xi'an. Its repository also holds
a Dallas–Fort Worth fine-tune that is not in the manuscript and diverged in training
(`CMVIT_CHECKPOINTS.md`), so it is not used; Cairo has none.

| city | CMViT zero-shot | ANCHOR zero-shot, city norm | ANCHOR zero-shot, Columbus norm | CMViT fine-tuned | ANCHOR fine-tuned |
|---|---|---|---|---|---|
| Phoenix | 0.8587 | 0.8513 ± 0.0026 | 0.8657 ± 0.0011 | 0.8672 | **0.8709 ± 0.0003** |
| Dallas–Fort Worth | 0.8131 | 0.7871 ± 0.0144 | 0.8248 ± 0.0010 | not used | **0.8323 ± 0.0003** |
| Cairo | 0.8496 | 0.8339 ± 0.0127 | 0.8664 ± 0.0011 | none | **0.8771 ± 0.0004** |
| Paris | 0.8260 | 0.8354 ± 0.0069 | 0.8577 ± 0.0014 | 0.8451 | **0.8674 ± 0.0005** |
| Xi'an | 0.8586 | 0.8791 ± 0.0007 | 0.8794 ± 0.0006 | 0.8735 | **0.8849 ± 0.0001** |

Under city normalisation, zero-shot ANCHOR is below CMViT in Phoenix and Cairo (paired interval
below 0), not significantly different in Dallas–Fort Worth and Paris (interval includes 0) and
above it in Xi'an. Fine-tuned, it is above CMViT's fine-tuned weights in all three cities where
they exist (intervals above 0).

Every number above is in the paper's generated tables, `results/paper/tables/`. The Columbus
rows for ANCHOR, the same-input variant, CMViT and NASA can be recomputed from the per-case
scores in this repository without a GPU:
`python ANCHOR_improved/scripts/paper_headline.py --check`.

## Layout

```
ANCHOR_improved/             the paper model (package anchor_improved); README.md there
  src/anchor_improved/         model, data pipeline, training, evaluation (docs/ARCHITECTURE.md)
  configs/                     base.yaml + experiments/: small/S20E2s.yaml (ANCHOR),
                               small/ANCHOR_composite.yaml (same input as CMViT), the ablation
                               rows (S20, S20E2, S40, S20E2s_DIR), cities/*_FT_<city>.yaml
                               (fine-tunes), senseiver/ (the retrained Senseiver baseline)
  scripts/                     train.py, evaluate.py, eval_geography.py, score_checkpoint.py,
                               paper_headline.py, build_last30_prior.py
  tools/code_fingerprint.py    proves the released code computes what the training code did
  PROVENANCE.json              per-file fingerprints against the training code
checkpoints/paper/           the 36 trained checkpoints behind the paper (MANIFEST.json, README.md)
results/paper/               per-case scores of the paper's models (Columbus) and the paper's
                             generated tables (tables/); README.md there
anchor_ntl/                  the benchmark framework the paper model is built on: data store,
                             frozen masks, CMViT's mask generator, the loss, the per-case metric,
                             baselines (methods/registry.py), and the earlier ANCHOR-B01 model
frozen/                      frozen evaluation sets: Benchmark A masks (track_a/), Benchmark B
                             sets (evalset_*), their mask bank (never regenerate)
results/cmvit_test/          per-case scores of the baselines on Benchmark A (and B01)
third_party/                 reference copies of baseline code and weights (CMViT, CRYSTAL,
                             plain Senseiver); third_party/README.md
docs/                        REVIEWERS, ARCHITECTURE, DATA, ADDING_A_METHOD; legacy/ (B01)
tests/                       test_paper_release (this release), B01 parity, frozen sets, metrics
data_products/               built data (git-ignored; docs/DATA.md)
PROTOCOL_FREEZE.md           the benchmark protocol (data, splits, masks, metrics, information rule)
CHANGELOG.md                 what changed in this release
LICENSE, CITATION.cff        MIT licence (exceptions: third_party/LICENSE-NOTICE.md); how to cite
```

## Two packages, one model

`anchor_ntl` was written first, as the benchmark framework together with an earlier 307K-parameter
model. The paper's model was then developed in `ANCHOR_improved/` on top of it. It imports
`anchor_ntl` for the data store, the frozen masks, CMViT's mask generator, the loss and the
per-case metric, and so is scored with exactly the benchmark's code.

`ANCHOR_improved/` is copied from the workspace where the checkpoints were trained, and keeps
that folder's name so that the training records still resolve (`run.json` paths and the method
audit's file references). Its code is unchanged except for docstrings and two path lookups. In this
public copy one default data folder is also a placeholder (`scripts/build_last30_prior.py`).
`tests/test_paper_release.py` checks this against `ANCHOR_improved/PROVENANCE.json`.

## The earlier model (ANCHOR-B01)

The model this repository first published as "ANCHOR" is a 307K-parameter retrieval
dual-encoder Senseiver: `anchor_ntl/model/`, `configs/anchor.yaml`, `checkpoints/anchor/`,
method `anchor` in the registry. On Benchmark A it scores 0.8540 ± 0.0004. **It is not the
paper's model.** ANCHOR beats it by +0.0040 [+0.0024, +0.0057] with a ninth of the parameters.
It is kept because the framework's tests, its variant checkpoints and earlier reports refer to
it. See [docs/legacy/ARCHITECTURE_B01.md](docs/legacy/ARCHITECTURE_B01.md) and
[docs/legacy/VARIANTS_B01.md](docs/legacy/VARIANTS_B01.md).

## Citation and licence

To cite the software, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository"). The
paper's citation will be added on publication, and the Zenodo DOI of the weights and benchmark
arrays when the record is published.

Our code, documentation, configurations and the ANCHOR checkpoints are released under the MIT
licence ([LICENSE](LICENSE)). Material derived from CMViT stays under CMViT's CC BY-NC 4.0 licence
(non-commercial use, with attribution): CMViT's code, weights and download script and the CRYSTAL
code in `third_party/`, and our re-implementation of CMViT's cloud-mask generator
(`anchor_ntl/masks/cmvit_mask.py`). The full list of those files, the licence text and the credits
to the CMViT authors are in [third_party/LICENSE-NOTICE.md](third_party/LICENSE-NOTICE.md). The
vendored Senseiver code keeps its BSD-3-Clause licence.
