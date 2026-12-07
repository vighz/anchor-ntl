# ANCHOR_improved: the paper's model

This folder is the paper's ANCHOR (configuration **S20E2s**, 33,843 parameters). It contains the
model, its data pipeline, training and evaluation, the configurations of every reported run,
and the scripts that train, score and tabulate them. It builds on the benchmark framework
`anchor_ntl` one level up: the data store, the frozen masks, CMViT's mask generator, the loss and
the per-case metric are imported from there unchanged.

Start with [../docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) (the model) and
[../docs/REVIEWERS.md](../docs/REVIEWERS.md) (checks and commands).

## Layout

```
src/anchor_improved/
  config.py            YAML loading: base.yaml + an experiment file (strict keys), config hash
  paths.py             every path, resolved from this repository's layout
  data/                store.py (one city), features.py (input channels, train-only standardisation),
                       batches.py (a night -> model inputs, neighbour search, leakage assertions),
                       priors.py (P30 or the Last_30 composite), time_features.py (unused by the paper model)
  models/              anchor.py (the model), e1_dynamic.py, e2_auxiliary.py, query_decoder.py,
                       retrieval.py, head.py, blocks.py; senseiver.py (the Senseiver baseline);
                       temporal.py, fusion.py (experiments, unused by the paper model)
  training/            trainer.py (loop, validation, checkpointing), losses.py
  evaluation/          evaluate.py (Benchmark A and B scoring with the benchmark's metric)
  geo/, utils/         static-map aggregation (unused by the paper model), run provenance
configs/
  base.yaml            every key and its default
  datasets.yaml        data sources (fields, prior, QA layers, frozen masks)
  schemas/features.yaml  the input-channel manifest
  experiments/small/   S20E2s (ANCHOR), ANCHOR_composite (same input as CMViT), and the variant rows:
                       S20 and S20_L800 (without E2), S20E2 (two-block E2), S40 and S40_L800 (wider),
                       S20E2s_DIR (direct head)
  experiments/cities/  <model>_FT_<city>: the city fine-tunes of ANCHOR, the same-input variant
                       and the Senseiver baseline
  experiments/senseiver/  Senseiver.yaml: the Senseiver baseline retrained under this protocol
scripts/
  train.py             train (and optionally score) one configuration and seed
  evaluate.py          score a run directory on val / test (Benchmark A) / trackb (Benchmark B)
  eval_geography.py    score a Columbus run zero-shot in the five other cities
  score_checkpoint.py  score a released checkpoint in a fresh run directory (wraps the two above)
  paper_headline.py    recompute the Columbus headline rows from shipped per-case scores (no GPU)
  build_last30_prior.py  build the Last_30 composite bank of a city from the raw GeoTIFFs
tools/code_fingerprint.py  docstring-free code fingerprints (PROVENANCE.json)
PROVENANCE.json        this code against the training code, file by file
```

S20_L800 and S40_L800 continue S20 and S40 from 400 to 800 epochs
(`scripts/train.py --init-from`).

## Relation to the training code

The checkpoints in `../checkpoints/paper/` were trained from a project folder with this name in
the authors' workspace, next to `anchor-ntl/`. This folder is a copy of its model code, configs
and scripts, with docstrings added for readers (each module's docstring ends with a "Paper
model" paragraph). Two path lookups were changed so the code runs inside this repository:

* `src/anchor_improved/paths.py` finds `anchor_ntl` in the parent folder;
* `src/anchor_improved/models/senseiver.py` finds the official Senseiver code in
  `third_party/senseiver_none/code/senseiver` (byte-identical to the original).

`PROVENANCE.json` records both fingerprints of every file (bytes and docstring-free syntax
tree), against the training code's. `tests/test_paper_release.py` checks that nothing else
changed.

Experiment switches that the paper's configurations do not use (calendar, weather and static
inputs, dense fusion, a second prior, the loss-wave extensions) are still in the code, because
the same code trained the variant rows. With the paper's configurations they are off;
`../docs/ARCHITECTURE.md` ("Not in the model") lists them.

## Caches

`cache/` (git-ignored) holds derived arrays. The paper model needs only
`cache/priors/<city>_{last30.npy,last30.json,frames.npy}`, and only for the same-input variant;
they come from the Zenodo record or from `scripts/build_last30_prior.py`. Set
`ANCHOR_IMPROVED_CACHE` to keep the cache elsewhere.
