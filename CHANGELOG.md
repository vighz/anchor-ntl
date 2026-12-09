# Changelog

## 1.0.1 (2026-12-09)

Added
- `NOTICE`: credits Perceiver IO (https://github.com/krasserm/perceiver-io, Apache-2.0), from which
  the vendored Senseiver model code derives, and lists the files concerned.
- `third_party/perceiver_io/LICENSE`: the Apache License 2.0 text, copied unchanged from the
  Perceiver IO repository (SHA-256 cfc7749b...; upstream has no NOTICE file).
- `requirements-columbus.txt` (Python 3.10.19, torch 2.8.0+cu126) and `requirements-cities.txt`
  (Python 3.11.13, torch 2.5.1+cu121): exact pins of the two environments the 6 Columbus
  checkpoints and the 30 city fine-tunes were trained in.

Fixed
- `requirements.txt` lists `fairscale`. The official Senseiver code imports it, and the training
  and scoring entry points load that code at start-up, so the GPU spot check
  (`score_checkpoint.py`) stopped with `ModuleNotFoundError` on a fresh install.
- `requirements.txt` no longer attributes Python 3.10.19 / torch 2.8.0 to every checkpoint: that
  holds for the Columbus runs only.

No code, weights, configs or results changed.

## 1.0.0 (2026-12-07): public release

The first public version, published at https://github.com/vighz/anchor-ntl as a single commit
with a fresh history. Its content is the lab's paper-v1 version (next entry) with these changes.

Changed
- Machine-specific values are placeholders: cluster and workstation paths (`<OSC_PROJECT_DIR>`,
  `<WORKSPACE>`, `<NTL_ROOT>`, `<HOME>`, ...), host names (`<OSC_NODE>`, `<LAB_WORKSTATION>`, ...),
  the cluster account (`<OSC_ACCOUNT>`) and user ids. In shell scripts the executable lines use
  `${NAME:?set NAME}`, so a script stops until the variable is set. This touches the `env.host`
  field of every `checkpoints/paper/*/run.json`, the training paths stored inside the ANCHOR-B01
  and Senseiver Lightning checkpoints, `slurm/`, `configs/global.yaml`, and a few scripts and
  documents. No weights changed: every `best.pt` in `checkpoints/paper/` is byte-identical to the
  lab copy, and the rewritten Lightning checkpoints have tensor-identical state_dicts.
- Every hash record of a changed file (`MANIFEST.json`, `PROVENANCE.json`) has the new SHA-256 and
  size and a `sanitized_for_public` note. `ANCHOR_improved/PROVENANCE.json` lists
  `scripts/build_last30_prior.py` under `functional_changes` (its default data folder is now a
  placeholder). `PROTOCOL_FREEZE.md` quotes the new hash of `anchor_ntl/data/h5tiles.py`, and the
  current hash of `anchor_ntl/methods/cmvit_released.py` (stale since paper-v1 commit d90581a;
  old and new values in a note under the table).
- `README.md` starts with install, CPU reproduction, the GPU spot check and the data download.
- `tests/test_metrics.py` and `tests/test_frozen_sets.py` skip, with the reason, the checks that
  need the training workspace or `data_products/`, so a fresh clone passes.

Removed
- `logs/readonly_snapshot_{before,after}.tsv`: an inventory of the private workspace's
  read-only folders (file names, sizes, times), kept in the lab copy only (`README_RUNLOG.md`).

Added
- `LICENSE` (MIT) and `CITATION.cff`.
- `third_party/LICENSE-NOTICE.md`: the CMViT-derived files, which stay under CMViT's CC BY-NC 4.0
  licence, the licence text and the credits.
- `third_party/senseiver_none/code/senseiver/LICENSE.md`: the upstream BSD-3-Clause licence of the
  vendored Senseiver code.

## paper-v1 (2026-12-06): the paper's model

The repository now holds the paper's ANCHOR. The model it previously called ANCHOR is
renamed **ANCHOR-B01** and kept as an earlier model.

Added
- `ANCHOR_improved/`: the paper's model (configuration S20E2s, 33,843 parameters) with its
  data pipeline, training, evaluation and the configurations of every reported run. It is copied
  from the training workspace; only docstrings and two path lookups changed
  (`ANCHOR_improved/PROVENANCE.json`).
- `checkpoints/paper/`: 36 checkpoints. ANCHOR and the same-input variant on Columbus
  (3 seeds each), and both models fine-tuned on five cities (3 seeds each), with SHA-256 in
  `MANIFEST.json`.
- `results/paper/`: per-case Benchmark A and B scores of both models in Columbus, and the
  paper's generated tables.
- `ANCHOR_improved/scripts/score_checkpoint.py`: scores a released checkpoint without
  modifying `checkpoints/`.
- `ANCHOR_improved/scripts/paper_headline.py`: recomputes the Columbus headline rows and paired
  intervals from the shipped per-case scores, with no GPU and no data download, and checks them
  against the paper's tables.
- `tests/test_paper_release.py`: manifest, config hashes, config resolution, code provenance,
  strict loading, headline reproduction, per-case consistency.
- `docs/REVIEWERS.md`, a new `docs/ARCHITECTURE.md` (the paper model), `CHANGELOG.md`,
  `requirements.txt`.
- `third_party/cmvit/checkpoints/*_{Phoenix,Paris,Xi'an,DFW}/checkpoint-999.pth`: CMViT's city
  fine-tunes, byte-identical. `third_party/cmvit/download/`: the raw-data download script, with
  its Earthdata credentials replaced by `EARTHDATA_USER` / `EARTHDATA_PASS`.

Changed
- `README.md`: rewritten around the paper's model and results.
- `docs/DATA.md`: the Zenodo record, rebuilding from raw tiles, Earthdata credentials.
- `anchor_ntl/methods/cmvit_released.py`: falls back to `third_party/cmvit/` when the workspace
  copy of the CMViT repository is absent. The loaded files are byte-identical.
- The registry method `anchor` is labelled ANCHOR-B01. Its behaviour and per-case scores are
  unchanged.
- B01 documents moved to `docs/legacy/` (`ARCHITECTURE_B01.md`, `VARIANTS_B01.md`), and the
  references to them were updated. B01-era documents (`PROTOCOL_FREEZE.md`,
  `README_RUNLOG.md`, `checkpoints/anchor/`, `checkpoints/variants/`) carry a note saying
  which model they mean. `anchor_ntl/freeze.py` writes the same note.
- `.gitignore`: the paper model's cache and logs; credential files.

Unchanged
- The benchmark: data products, splits, frozen masks, metric code and every per-case score in
  `results/cmvit_test/`.
- ANCHOR-B01's code, configs, checkpoints and parity tests.
