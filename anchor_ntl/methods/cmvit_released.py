"""anchor_ntl/methods/cmvit_released.py — "CMViT (released checkpoint)".

Evaluates the Orry/Huang team's OWN trained weights (REU-2025-Orry-main/models/models/) with
THEIR model code (`models_CMViT_multi_input_v1.py`, imported read-only) and their
preprocessing: per-city (x - global_mean) / global_std on both channels, NaN kept in the
radiance channel (the model maps NaN -> -1 inside `forward_encoder` and always masks NaN
patches), x2 = the 30-most-recent-clear-observation mean (`Last_30_Clear_Average`, manuscript
p.14), cloud-free. No weights are changed; CMViT is never retrained in this run.

The timm-0.4.12 `qk_scale` shim and numpy alias shims are adapted from
columbus_ntl/cmvit_repro.py (same author, same workspace).
"""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True                       # never write __pycache__ into REU-2025-Orry-main

import numpy as np

for _a, _t in [("float", float), ("int", int), ("bool", bool), ("object", object)]:
    if not hasattr(np, _a):
        setattr(np, _a, _t)

from anchor_ntl.config import READONLY

REU = READONLY["orry"]
MODELS = REU / "models" / "models"
if not MODELS.is_dir():
    # Release layout (no workspace): the byte-identical copies vendored in third_party/cmvit/
    # (model code, util/pos_embed.py, checkpoints/<folder>/checkpoint-<epoch>.pth; PROVENANCE.json).
    from anchor_ntl.config import PROJ
    REU = PROJ / "third_party" / "cmvit"
    MODELS = REU / "checkpoints"
if str(REU) not in sys.path:
    sys.path.insert(0, str(REU))

import timm.models.vision_transformer as _vit        # noqa: E402
_OrigBlock = _vit.Block


class _Block(_OrigBlock):                            # timm 0.4.12 dropped the qk_scale kwarg
    def __init__(self, *a, qk_scale=None, **k):
        super().__init__(*a, **k)


_vit.Block = _Block

import torch                                          # noqa: E402

# Columbus normalisation: absent from the twoin ckpt args, present (identical) in every sibling
# Columbus ckpt (Baseline_MAE_Trained, CMViT_random_mask, CMViT_regular_loss).
COLUMBUS_NORM = (7.006749153137207, 17.97350311279297)

# The published CMViT is Columbus checkpoint-924: CMVIT-Publication-main/CMViT_NTL_final/
# checkpoint-924.pth is byte-identical to the REU copy, the city fine-tunes start from it, and
# it reproduces the manuscript's Fig. 5 (R2_COD 0.8447 vs 0.845; fusion-prior-ablation-ntl).
# checkpoint-4999 (end of schedule) is kept only as a labelled sensitivity row.
CHECKPOINTS = {                                       # city -> (folder, epoch used)
    "columbus": ("CMViT_NTL_twoin_v1_0.75", 924),
    "columbus_4999_sensitivity": ("CMViT_NTL_twoin_v1_0.75", 4999),
    "phoenix": ("CMViT_NTL_twoin_v1_0.75_Phoenix", 999),
    "paris": ("CMViT_NTL_twoin_v1_0.75_Paris", 999),
    "xian": ("CMViT_NTL_twoin_v1_0.75_Xi'an", 999),
    "dfw": ("CMViT_NTL_twoin_v1_0.75_DFW", 999),
}


def load(folder: str, epoch: int, device="cpu"):
    import models_CMViT_multi_input_v1 as twoin       # read-only import
    ck = torch.load(MODELS / folder / f"checkpoint-{epoch}.pth", map_location=device,
                    weights_only=False)
    args = vars(ck["args"]) if not isinstance(ck["args"], dict) else ck["args"]
    model = twoin.CMViT_NTL().to(device).eval()
    missing, unexpected = model.load_state_dict(ck["model"], strict=True)
    assert not missing and not unexpected
    norm = ((args["global_mean"], args["global_std"]) if "global_mean" in args
            else COLUMBUS_NORM)
    return model, norm, args, int(ck.get("epoch", epoch))


@torch.no_grad()
def reconstruct(model, norm, radiance, x2, mask_ratio=0.75, seed=33, device="cpu"):
    """The model's own forward path: its simulated cloud mask at `mask_ratio` (NaN patches
    always masked) -> full-grid reconstruction in radiance units, plus the patch mask."""
    mu, sd = norm
    ch0 = (radiance - mu) / sd
    ch1 = (x2 - mu) / sd
    assert np.isfinite(ch1).all(), "x2 must be cloud-free (model asserts no NaN)"
    imgs = torch.from_numpy(np.stack([ch0, ch1])[None]).float().to(device)
    _, pred, mask = model(imgs, mask_ratio, seed=seed)
    out = model.unpatchify(pred)[0, 0].cpu().numpy() * sd + mu
    return out, mask[0].cpu().numpy().astype(bool)
