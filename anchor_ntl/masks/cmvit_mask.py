"""anchor_ntl/masks/cmvit_mask.py — CMViT's synthetic cloud mask, self-contained.

The CMViT paper hides 2x2 patches in cloud-shaped blobs. This is the same generator, op for
op (torch RNG, reflect padding, 11x11 box filter, int() target, topk), copied from
conditional-senseiver-ntl/cmvit_mask.py, where it is certified bit-identical to the paper's
``simulated_cloud_masking``. Training draws masks with it; the frozen test masks
(frozen/track_a/masks_test_<city>.npz) were generated with it.

  * a 2x2 patch counts as already cloudy if ANY of its pixels is missing;
  * per-patch uniform noise is box-smoothed (11 x 11), and the highest-scoring clear patches
    are added until the TOTAL masked fraction of the patch grid reaches ``mask_ratio``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PATCH = 2
KERNEL = 11


def nan_patches(avail: np.ndarray, height: int, width: int, patch: int = PATCH) -> np.ndarray:
    """(nh, nw) bool: True where the patch contains any unavailable pixel."""
    grid = np.zeros(height * width, dtype=bool)
    grid[avail] = True
    clear = grid.reshape(height // patch, patch, width // patch, patch).all(axis=(1, 3))
    return ~clear


def masked_patches(nan_patch: np.ndarray, mask_ratio: float, seed: int,
                   kernel: int = KERNEL) -> np.ndarray:
    """(nh, nw) bool masked patches (True = hidden), CMViT's rule for one frame."""
    nh, nw = nan_patch.shape
    n = nh * nw
    nan_flat = torch.from_numpy(np.ascontiguousarray(nan_patch.reshape(1, n)))
    gen = torch.Generator().manual_seed(int(seed))
    noise = torch.rand(1, 1, nh, nw, generator=gen)
    pad = kernel // 2
    smooth = F.conv2d(F.pad(noise, (pad, pad, pad, pad), mode="reflect"),
                      torch.ones(1, 1, kernel, kernel) / (kernel * kernel)).view(1, n)
    add_count = (int(mask_ratio * n) - nan_flat.sum(dim=1)).clamp(min=0)
    max_add = int(add_count.max().item())
    cloud = torch.zeros_like(smooth, dtype=torch.bool)
    if max_add > 0:
        score = smooth.clone()
        score[nan_flat] = -float("inf")
        idx = torch.topk(score, max_add, dim=1).indices
        cloud.view(-1)[idx[torch.arange(max_add).unsqueeze(0) < add_count.unsqueeze(1)]] = True
    return (nan_flat | cloud).view(nh, nw).numpy()


def is_visible(avail: np.ndarray, height: int, width: int, mask_ratio: float, seed: int,
               patch: int = PATCH) -> np.ndarray:
    """bool over ``avail``: True = visible (model input), False = hidden (to predict)."""
    mp = masked_patches(nan_patches(avail, height, width, patch), mask_ratio, seed)
    return ~np.repeat(np.repeat(mp, patch, 0), patch, 1).reshape(-1)[avail]


def visible_from_packed(packed_row: np.ndarray, patch_grid, avail: np.ndarray,
                        patch: int = PATCH) -> np.ndarray:
    """``is_visible`` for a stored frozen mask (np.packbits of the (nh, nw) masked patches)."""
    nh, nw = (int(v) for v in patch_grid)
    mp = np.unpackbits(packed_row)[:nh * nw].astype(bool).reshape(nh, nw)
    return ~np.repeat(np.repeat(mp, patch, 0), patch, 1).reshape(-1)[avail]
