# Checkpoints behind the paper

36 training runs, copied unchanged from the runs that produced the paper's numbers.
`MANIFEST.json` gives, for each run, the paper name, config, seed, config hash, best epoch,
best validation loss, the code hash at training time, the starting checkpoint of a fine-tune,
and the size and SHA-256 of every file. `tests/test_paper_release.py` checks all of it.

| folders | paper name | runs |
|---|---|---|
| `S20E2s_seed{42,43,44}_full` | ANCHOR (Columbus) | 3 |
| `ANCHOR_composite_seed{42,43,44}_full` | ANCHOR, same input as CMViT (shipped Last_30) | 3 |
| `S20E2s_FT_<city>_seed{42,43,44}_full` | ANCHOR fine-tuned on Phoenix, Dallas–Fort Worth, Cairo, Paris, Xi'an | 15 |
| `ANCHOR_composite_FT_<city>_seed{42,43,44}_full` | the same-input variant fine-tuned on each city | 15 |

All have 33,843 trainable parameters. Each folder has four files:

| file | content |
|---|---|
| `best.pt` | `torch.save` dict: `model` (state dict), `epoch` (0-based best epoch), `val_loss`, `config_hash`, `feature_stats` (the input standardisation the model was trained with) |
| `config_resolved.yaml` | the full configuration (base.yaml merged with the experiment file) |
| `feature_stats.json` | the same standardisation, readable |
| `run.json` | the training record: command, Slurm job, GPU, code version, data fingerprints, timings, validation and test summaries |

Load one in Python (run from the repository root):

```python
import sys, torch
sys.path.insert(0, "ANCHOR_improved/src")
from anchor_improved import config as C
from anchor_improved.training.trainer import build

run = "checkpoints/paper/S20E2s_seed42_full"
cfg = C.to_cfg(C._read(f"{run}/config_resolved.yaml"))
ck = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=False)
city, builder, model = build(cfg, ck["feature_stats"])     # needs data_products/ (docs/DATA.md)
model.load_state_dict(ck["model"], strict=True)              # model.n_params == 33843
```

To score one, use `ANCHOR_improved/scripts/score_checkpoint.py` (docs/REVIEWERS.md §3).

`run.json` and `config_resolved.yaml` paths start with `ANCHOR_improved/`. They were written
in the training workspace, where this project folder had the same name, and they resolve
unchanged from this repository's root. Fine-tunes record their starting point as
`ANCHOR_improved/runs/<Columbus run>/best.pt`; in this repository that file is
`checkpoints/paper/<Columbus run>/best.pt`.
