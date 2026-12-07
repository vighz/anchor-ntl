# Guide for reviewers

This page is for checking the paper's claims. It is organised by effort: first what needs
neither a GPU nor a download, then re-scoring the released checkpoints, then re-training.
Run every command from the repository root with `PYTHONDONTWRITEBYTECODE=1` set.

## Names used in the paper and in the code

| paper | code, configs and checkpoint folders |
|---|---|
| ANCHOR | configuration **S20E2s** (`ANCHOR_improved/configs/experiments/small/S20E2s.yaml`); checkpoints `checkpoints/paper/S20E2s_seed{42,43,44}_full` |
| ANCHOR, same input as CMViT (shipped Last_30) | **ANCHOR_composite** (`.../small/ANCHOR_composite.yaml`); `checkpoints/paper/ANCHOR_composite_seed*_full` |
| ANCHOR fine-tuned on a city | `S20E2s_FT_<city>` (`.../cities/S20E2s_FT_<city>.yaml`); `checkpoints/paper/S20E2s_FT_<city>_seed*_full` |
| Benchmark A | "track A": CMViT's own test, 171 Columbus test nights x 50 frozen masks (`frozen/track_a/`) |
| Benchmark B | "track B": real cloud shapes on clear nights, 81 nights x 35 masks (`frozen/evalset_test_<city>.*`) |
| P30 | the strict prior: mean of each pixel's last 30 clear observations strictly before the night (`anchor_ntl/priors/strict_bank.py`) |
| Last_30 / NASA temporal composite | the 30-observation composite CMViT takes as its second input; also scored alone as the "NASA temporal" baseline |
| without E2 / two-block E2 / wider / direct head | S20 (800 epochs: `S20_L800`), S20E2, S40 (`S40_L800`), S20E2s_DIR |
| ANCHOR-B01 | the earlier 307K-parameter model in `anchor_ntl/model/` (not the paper's model; README.md) |

## 1. Checks without a GPU or the data (about five minutes)

```bash
pip install -r requirements.txt
python -m tests.test_paper_release
python ANCHOR_improved/scripts/paper_headline.py --check
```

`tests/test_paper_release.py` checks seven things. Check 5 needs the data and is skipped
without it.

1. **Manifest.** Every checkpoint file matches `checkpoints/paper/MANIFEST.json` (size and SHA-256).
2. **Config hash.** Each checkpoint's resolved config hashes to the value stored in its `run.json` and `best.pt`.
3. **Configs resolve.** The shipped experiment configs resolve to the same hashes, so they are the configs the checkpoints were trained from.
4. **Code provenance.** The released code computes exactly what the training code computed. Its abstract syntax tree, with docstrings removed, equals the training code's in 34 files. The only exceptions are two path lookups that let the code run inside this repository (`ANCHOR_improved/PROVENANCE.json`, `ANCHOR_improved/tools/code_fingerprint.py`). This check is skipped under a Python minor version other than 3.11, because the AST text format differs between versions.
5. **Models.** Every checkpoint builds from its config and loads with `strict=True`, with 33,843 trainable parameters.
6. **Headline.** `paper_headline.py` recomputes the Columbus rows (ANCHOR, the same-input variant, CMViT-924 and NASA, on Benchmark A, B and B at ≥ 80 % missing) and the paired intervals against CMViT and NASA. The inputs are the per-case scores in `results/paper/columbus/` and `results/cmvit_test/`, and every value must equal the paper's stored tables in `results/paper/tables/`. The statistics functions are copied verbatim from the script that made the paper's tables.
7. **Per-case files.** The shipped per-case files agree with their summaries.

## 2. Where each result comes from

| paper item | generated table (in `results/paper/tables/`) | per-case scores | how it is computed |
|---|---|---|---|
| Benchmark A and B, all methods | `B24_TABLES.md` (Track A; Track B all and ≥ 80 %; by missing band; by mask kind) | ANCHOR and the same-input variant: `results/paper/columbus/<run>/metrics_{test,trackb}.csv`. CMViT-924 and NASA on A: `results/cmvit_test/metrics_{cmvit924,nasa30}.csv`. On B: `results/paper/columbus/trackb_reference/*.npz`. Other baselines: Zenodo | median over cases per run, mean ± sd over seeds; `paper_headline.py` |
| paired comparisons (ΔR², ΔMAE, nights won) | `B24_significance.json`, `A25_significance25.json` | same | per-night means; 7-night moving-block bootstrap (10,000 resamples, rng 0) |
| same-input variant | `A25_TABLES25.md`, `A25_significance25.json` | `results/paper/columbus/ANCHOR_composite_seed*_full/` | same code as Benchmark A/B |
| cities, zero-shot and fine-tuned | `B24_TABLES.md` (Cities), `CITIES_VS_CMVIT_S20E2s.md`, `CITIES_VS_CMVIT_ANCHOR_composite.md` | Zenodo (per city); re-score with `score_checkpoint.py --geography` or a fine-tune checkpoint | same metric, each city's full test set x 50 masks |
| ANCHOR variants (without E2, wider, direct head, inference ablations) | `B24_TABLES.md` ("ANCHOR variants") | Zenodo | configs in `ANCHOR_improved/configs/experiments/small/` |
| parameter counts | `docs/ARCHITECTURE.md` (Parameter count) | — | `model.n_params` after a strict load (check 5) |
| architecture | `docs/ARCHITECTURE.md` | — | verified against the code and checkpoints |

## 3. Re-scoring the released checkpoints (needs the data and a GPU)

Download the Zenodo record and unpack it (docs/DATA.md), then:

```bash
# Benchmark A, one seed: 8,550 cases, about 25 min on a V100
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test --compare
# a two-night spot check (100 cases), compared case by case with the paper's per-case file
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split test --limit 2 --compare
# Benchmark B
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --split trackb --compare
# zero-shot cities, CMViT's protocol (city statistics) and Columbus statistics
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --geography --norm city
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_seed42_full --geography
# a fine-tuned city model, on that city's test set
python ANCHOR_improved/scripts/score_checkpoint.py --ckpt checkpoints/paper/S20E2s_FT_xian_seed42_full --split test
```

Each command copies the checkpoint to `ANCHOR_improved/runs/<name>/` and runs the unchanged
scoring script there. The per-case CSV gets one row per (night, mask) with R² (COD), MAE, RMSE,
bias and more; the JSON gets the medians. With `--compare`, every scored case is checked against
the paper's per-case file and the largest difference per metric is printed. The shipped files
are rounded to six decimals, and GPU arithmetic can differ in the last digits between devices.

The baselines are scored by the framework:
`python -m anchor_ntl.eval.cmvit_test --method cmvit924` (CMViT's released checkpoint 924
with its shipped second input; needs `timm` and the CMViT code in `third_party/cmvit/`), and
`--method nasa30` (NASA's composite as a prediction). `docs/ADDING_A_METHOD.md` lists the
methods.

## 4. Re-training (needs the data and a GPU; about 10 h per seed on a V100)

```bash
python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/small/S20E2s.yaml --seed 42 --run-mode full --score-test --snapshot-best-at 400,600 --score-snapshots
python ANCHOR_improved/scripts/train.py --config ANCHOR_improved/configs/experiments/cities/S20E2s_FT_paris.yaml --seed 42 --run-mode full --score-test --init-weights checkpoints/paper/S20E2s_seed42_full
```

These are the commands recorded in the checkpoints' `run.json`, with paths relative to this
repository. Training is seeded (`torch.manual_seed`; every mask and query draw is keyed on
seed, epoch and batch). It is not bit-reproducible across GPUs and library versions, so expect
seed-level, not bit-level, agreement. The checkpoint kept is the epoch with the lowest
validation loss. Test scores are never used during training.

## 5. Reading the model code

In this order (paths under `ANCHOR_improved/src/anchor_improved/`). Each module's docstring ends
with a "Paper model" paragraph that says which of its code paths the paper's configuration uses.

1. `data/batches.py`: how a night becomes model inputs. Visible and hidden pixels, the seven
   nights, the 32 neighbours, and the two leakage assertions.
2. `models/anchor.py`: the whole model in about 50 lines. `encode` runs once per night and
   `decode` runs for any block of pixels.
3. `models/e1_dynamic.py`, `models/e2_auxiliary.py`: the two encoders.
4. `models/query_decoder.py`, `models/retrieval.py`, `models/head.py`: decoder, local read,
   prior-anchored head.
5. `training/trainer.py` and `anchor_ntl/model/loss.py`: the training loop and the loss.
6. `evaluation/evaluate.py` and `anchor_ntl/eval/cmvit_test.py`: the benchmark cases and the
   per-case metric.

[ARCHITECTURE.md](ARCHITECTURE.md) gives every step with shapes.

## 6. Facts a careful reader may want

- **Information used.** ANCHOR uses only tonight's visible pixels and earlier nights. The
  target night's hidden pixels never reach the encoder or the neighbour search; two runtime
  assertions in `data/batches.py` guard this. CRYSTAL and Hao et al., as published, use later
  nights. They are marked as such in every table.
- **Model selection.** ANCHOR's configuration was chosen among causal configurations with fewer
  trainable parameters than CMViT. It has the highest validation R² of these (tied with S20E2,
  which is 17 % larger). A wider single-encoder model (S40, 41,555 parameters, slightly larger
  than CMViT) scores higher on Benchmark A; it is reported in the variants table.
- **Same-input variant.** Its σ (the fixed residual scale in the head) was refitted on all
  training nights (0.04384, against ANCHOR's inherited 0.03793). Its small differences from
  ANCHOR are therefore not attributed to the composite, and the paper says "on par".
- **α is not an uncertainty.** It gates the correction, and its training mean is about 0.999.
  The model gives no uncertainty estimate.
- **Training length.** 800 epochs. The best epochs (719, 783, 793) are near the end, so
  convergence is not claimed.

## 7. What is not in the repository and why

- **The derived data (about 24 GB)** is in the Zenodo record, not in git. The raw VNP46A2 tiles
  are public at NASA (docs/DATA.md).
- **Per-case scores of the baselines on Benchmark B and in the cities, and of the variants**,
  are in the Zenodo record. The repository ships the Columbus per-case scores needed for the
  headline rows.
- **Experiment history.** The experiments that led to ANCHOR (other architectures, inputs,
  losses) were run in a private workspace. Their reports are not part of this release.
