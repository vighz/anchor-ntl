# ANCHOR checkpoints

> **Legacy (ANCHOR-B01).** These are the earlier 307K-parameter checkpoints, not the paper's model. The paper's checkpoints are in `checkpoints/paper/` (README.md there). B01 is kept because `tests/test_anchor_parity.py`, the registry method `anchor` and the variant checkpoints refer to it.

The three published training runs of ANCHOR (configs/anchor.yaml), one per seed.

| file | seed | epoch kept (lowest validation loss) | median R²_COD on CMViT's test | MAE | RMSE |
|---|---|---|---|---|---|
| `seed0.pt` | 0 | 189 | 0.8536 | 2.007 | 6.214 |
| `seed1.pt` | 1 | 193 | 0.8541 | 1.988 | 6.224 |
| `seed2.pt` | 2 | 193 | 0.8543 | 1.989 | 6.219 |

* `seed<k>.pt`: clean format (`anchor_ntl.model.checkpoint.load`). It contains the full
  `AnchorConfig` (architecture and the data constants: normalisation, anomaly scale sigma,
  f_p standardiser), the weights (306,843 parameters) and provenance.
* `legacy/seed<k>.ckpt`: the untouched PyTorch Lightning files written by the original
  training runs (OSC Pitzer, 2026-10-18, `fusion-prior-ablation-ntl`, run
  `p30_ep200_retr32lin_simple__attention_seed<k>`). They include the optimiser state.
* `MANIFEST.json`: source path, epoch and sha256 of every file.

The clean files were made with `python -m anchor_ntl.model.convert`. The conversion renames
every tensor and drops the 4 trust-gate weights that multiplied always-zero inputs (hence
306,843 rather than 306,847 parameters). `tests/test_anchor_parity.py` checks that the clean
checkpoints reproduce all 8,550 published per-case test scores (largest difference 1e-6).

Training data: Columbus, nights up to 2023-03-11; validation 2023-03-12 to 2024-03-11.
The test nights (2024-03-12 to 2025-01-30) were never used for training or selection.
