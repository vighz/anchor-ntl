# Checkpoints of tested ANCHOR variants

> **Legacy (ANCHOR-B01).** Variants of the earlier B01 model, not of the paper's model. The paper's ablation rows are configs in `ANCHOR_improved/configs/experiments/small/`.

Converted from the original training runs (`python -m anchor_ntl.model.convert --variants`);
each folder has `seed<k>.pt` (clean), `legacy/seed<k>.ckpt` (original) and `MANIFEST.json`.
Each checkpoint's configuration equals `configs/variants/<name>.yaml` exactly (checked at
conversion), and each reproduces its published per-case test scores (50 cases checked;
references in `results/cmvit_test/reference/variants/`).

| folder | change from ANCHOR | seeds | median R²_COD (published) |
|---|---|---|---|
| `no_prior_features` | no local prior features in the pixel question | 0, 1, 2 | 0.8476 ± 0.0007 |
| `prior_features_in_e2` | those features in encoder 2's image instead | 0, 1, 2 | 0.8464 ± 0.0013 |
| `e2_blanking` | encoder-2 image zeroed on 30 % of training nights | 0, 1, 2 | 0.8530 ± 0.0005 |
| `k8` | 8 nearest visible pixels | 0 | 0.8525 |
| `k16` | 16 | 0 | 0.8535 |
| `k64` | 64 | 0 | 0.8538 |

ANCHOR itself: `checkpoints/anchor/` (0.8540 ± 0.0004).
