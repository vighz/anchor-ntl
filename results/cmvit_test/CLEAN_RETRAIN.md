# ANCHOR retrained from scratch with the clean trainer

`anchor_ntl.train.anchor_train` with `configs/anchor.yaml`, seeds 0-2, OSC Pitzer
(jobs 56546329/30/32, 2026-10-22, code 5d78a4f, about 4 h each incl. scoring), scored with
`anchor_ntl.eval.cmvit_test` on CMViT's test (8,550 cases). Compared with the published
checkpoints (`checkpoints/anchor/`, trained by the original code on 2026-10-18).

| seed | best val loss, clean / original | best epoch, clean / original | median R²_COD, clean / published | MAE | RMSE | wins vs CMViT-924 |
|---|---|---|---|---|---|---|
| 0 | 0.005311 / 0.005317 | 194 / 189 | 0.8530 / 0.8536 | 2.003 / 2.007 | 6.238 / 6.214 | 71 % |
| 1 | 0.005318 / 0.005318 | 193 / 193 | 0.8535 / 0.8541 | 1.989 / 1.988 | 6.232 / 6.224 | 70 % |
| 2 | 0.005320 / 0.005321 | 199 / 193 | 0.8536 / 0.8543 | 1.990 / 1.989 | 6.225 / 6.219 | 69 % |
| mean ± sd | | | **0.8534 ± 0.0003** / 0.8540 ± 0.0004 | 1.994 / 1.995 | 6.232 / 6.219 | |

Paired per case against the published checkpoint of the same seed: the clean run wins
53 / 46 / 38 % of cases; mean R²_COD differs by +0.0007 / −0.0003 / −0.0023.

**Reading.** Training is equivalent: the best validation losses agree to 1e-5 at every seed,
and `tests/test_anchor_parity.py` shows the batches and the loss are identical. The runs are
not bit-identical because the clean model creates its layers in a different order, so its
random starting weights and batch order differ. On the test set the clean runs land 0.0006
lower in median R²_COD at each seed (about 1.5 seed sd), with the same MAE and RMSE 0.006 to
0.024 higher. That is the size of run-to-run variation (the published seeds themselves span
0.8536 to 0.8543). Both sets beat CMViT on the same 69-71 % of cases. The published
checkpoints stay the reported ANCHOR.

Per-case scores: `metrics_anchor_clean_seed<k>.csv`. Checkpoints and logs (git-ignored):
`runs/anchor/anchor_clean_seed<k>/`.
