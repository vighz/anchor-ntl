# CMViT reference copy

Source: `REU-2025-Orry-main/` (the authors' code release, CC BY-NC 4.0, `LICENSE`) and
`CMVIT-Publication-main/` (the publication repo). Unmodified; sha256 in `PROVENANCE.json`.
Not imported: `anchor_ntl/methods/cmvit_released.py` loads the workspace originals.

| file | what it is |
|---|---|
| `models_CMViT_multi_input_v1.py` | the two-input CMViT (`CMViT_NTL`): tonight's image + the 30-night mean (`Last_30`) in the decoder. Used for checkpoints 924, 4999 and 1299 |
| `models_CloudMask_ViT.py` | the single-input masked autoencoder, used for the spatial-only ablation (checkpoint 1849) |
| `util/pos_embed.py` | 2-D sin-cos position embedding both model files import (`util.pos_embed`) |
| `checkpoints/CMViT_NTL_twoin_v1_0.75/checkpoint-924.pth` | **the published CMViT**, byte-identical to `CMVIT-Publication-main/CMViT_NTL_final/checkpoint-924.pth`; row `cmvit924` (R²_COD 0.8447) |
| `checkpoints/CMViT_NTL_twoin_v1_0.75/checkpoint-4999.pth` | end of the same run; row `cmvit4999` |
| `checkpoints/CMViT_random_mask/checkpoint-1299.pth` | random-mask ablation (paper Fig. 4); row `cmvit_randmask` |
| `checkpoints/Baseline_MAE_Trained/checkpoint-1849.pth` | no-30-night-input ablation (paper Fig. 4); row `cmvit_spatialonly` |
| `checkpoints/*/losses.txt` | per-epoch train/test loss of each run; the ablation epochs follow the rule that picked 924 (first save after the test-loss minimum) |
| `publication/` | `models_CMViT_final.py`, `inference_CMViT.py`, `README.md` from the publication repo |

Requirements to run them: `timm` (PatchEmbed, Block) and torch. Normalisation is the
Columbus mean/std (7.0067, 17.9735) stored in each checkpoint's `args`. The city fine-tune
checkpoints (Phoenix, Paris, Xi'an, DFW) are not copied; see `CMVIT_CHECKPOINTS.md` for the
full inventory and which training dates each one saw.
