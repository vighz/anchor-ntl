# Plain Senseiver (no prior) reference copy

The "untouched" Senseiver row: the original Senseiver architecture trained on Columbus with
tonight's visible pixels only, no 30-night prior, no second encoder, no retrieval. It is the
starting point ANCHOR was built from, and shows how much the prior and the later changes add.
Reference only: it is **not** a registered method and nothing here is imported.

R²_COD on CMViT's test (171 nights x 50 masks, median of 8,550 cases):
0.7187 / 0.7251 / 0.7154 for seeds 0 / 1 / 2, **0.7197 ± 0.0049**; MAE 2.655, RMSE 8.492,
Bias −0.600. Per-case scores: `results/cmvit_test/reference/metrics_senseiver_none_seed<k>.csv`.

## What is here

`code/` mirrors the workspace layout, so the original imports resolve if this folder is set
as the workspace root (the trainer adds `fusion-prior-ablation-ntl/`,
`dual-encoder-senseiver-ntl/`, `columbus_ntl/`, `senseiver/` and `knn/` to `sys.path`).

| file | role |
|---|---|
| `code/senseiver/model.py`, `network_light.py`, `positional.py`, `dataloaders.py` | the original Senseiver: encoder, decoder, Fourier position code, base loader |
| `code/knn/senseiver_knn.py`, `knn_decoders.py`, `film.py` | `SenseiverKNN`, the Lightning module the Columbus model subclasses; with `n_prior: 0` its kNN-prior path is off and it is the plain Senseiver |
| `code/columbus_ntl/columbus_model.py`, `columbus_loader.py`, `columbus_data.py`, `scattered_knn_prior.py`, `report_columbus.py` | Columbus model wrapper, masked-frame loader, data access, metrics |
| `code/dual-encoder-senseiver-ntl/paths.py`, `val_metric.py` | path setup, validation mask bank |
| `code/fusion-prior-ablation-ntl/train_senseiver_none.py` | the trainer that produced the checkpoints (cmvit_pub split, min-validation-loss checkpoint, 120 epochs) |
| `code/fusion-prior-ablation-ntl/configs/senseiver_none.yaml` | its config (latent 32 x 16, 2,048 pixels x 2 frames per batch, lr 1e-4, cloud-shaped training masks) |
| `code/fusion-prior-ablation-ntl/dyn_loader.py`, `fp_scoring.py` | CMViT split and the test scoring it used |
| the other files under `code/` | the rest of the trainer's local import closure (helpers from `dual-encoder-senseiver-ntl`, `conditional-senseiver-ntl`, `exogenous-prior-senseiver-ntl`, `knn/`, `senseiver/`), copied so every import resolves; the plain run does not use their prior or retrieval paths |
| `checkpoints/seed<k>/best-epoch=*.ckpt` | the three trained seeds (Lightning checkpoints; best epochs 118 / 116 / 119), with `metrics.csv` training logs |

Retraining was done on OSC Pitzer from the workspace
(`python fusion-prior-ablation-ntl/train_senseiver_none.py --seed <k>`); it needs the
original `columbus_ntl` data files, which are not in this repo.
