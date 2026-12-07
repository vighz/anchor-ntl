"""conditional-senseiver-ntl/cmvit_mask.py

Bit-faithful reproduction of CMViT's artificial cloud mask, for the eval harness.

Why this exists: ``columbus_ntl/columbus_data.py:orry_patch_mask`` is *algorithmically*
faithful to CMViT's ``simulated_cloud_masking`` but uses numpy RNG + scipy
``uniform_filter`` + ``round`` + ``argpartition``, whereas CMViT uses **torch** RNG +
``F.pad(reflect)`` + ``conv2d`` + ``int()`` truncation + ``topk``. Those differ bit-for-bit
(different RNG streams, different reflect conventions at borders). For an apples-to-apples
claim the EVAL mask must equal CMViT's exactly, so here we:

  * ``cmvit_masked_patch`` / ``cmvit_is_sensor`` — a lightweight torch reimplementation of
    ONLY the mask core (no encoder/x_visible bookkeeping), used by the harness; and
  * ``reu_reference_mask`` — CMViT's *actual* ``simulated_cloud_masking``, extracted
    byte-for-byte from the read-only REU source via AST and executed with only torch in
    scope (no timm import / no monkey-patch), used to CERTIFY the fast core is bit-identical
    (see scripts/assert_mask_identical.py).

Convention (matches ``orry_patch_mask``): work on a ``patch``x``patch`` grid; a patch is
"cloudy" if ANY of its pixels is missing; smooth per-patch noise with a k x k box; add the
top-scoring clear patches until TOTAL patch-grid missingness hits ``mask_ratio`` (the
paper's ``target = int(mask_ratio * L)``). Returns ``is_sensor`` over a frame's available
pixels (True = sensor/visible; masked available pixels = queries, which are scored).
"""
from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

_REU_FILE = (Path(__file__).resolve().parent.parent / "REU-2025-Orry-main"
             / "models_CloudMask_ViT.py")


# ── fast core (used by the harness; certified bit-identical to REU below) ────────────────

def cmvit_masked_patch(nan_patch, mask_ratio, seed, k=11):
    """CMViT mask core for a single frame (N=1), mirroring REU op-for-op.

    nan_patch: (nh, nw) bool, True where the 2x2 patch contains any missing pixel.
    Returns (nh, nw) bool masked_patch (True = masked/query patch).
    """
    nh, nw = nan_patch.shape
    L = nh * nw
    nan_flat = torch.from_numpy(np.ascontiguousarray(nan_patch.reshape(1, L)))  # bool [1,L]
    nan_count = nan_flat.sum(dim=1)                                             # [1]

    gen = torch.Generator().manual_seed(int(seed))            # torch RNG (== REU)
    noise = torch.rand(1, 1, nh, nw, generator=gen)           # [1,1,nh,nw]
    avg_kernel = torch.ones(1, 1, k, k) / (k * k)
    pad = k // 2
    noise_padded = F.pad(noise, (pad, pad, pad, pad), mode="reflect")  # torch reflect (== REU)
    smooth = F.conv2d(noise_padded, avg_kernel)               # [1,1,nh,nw]
    flat = smooth.view(1, L)                                  # [1,L]

    target_mask = int(mask_ratio * L)                         # int() truncation (== REU)
    add_count = (target_mask - nan_count).clamp(min=0)        # [1]
    max_add = int(add_count.max().item())

    cloud_flat = torch.zeros_like(flat, dtype=torch.bool)
    if max_add > 0:
        safe = flat.clone()
        safe[nan_flat] = -float("inf")
        idx = torch.topk(safe, max_add, dim=1).indices        # [1,max_add] (== REU topk)
        arange = torch.arange(max_add).unsqueeze(0)
        to_take = arange < add_count.unsqueeze(1)             # first add_count entries
        abs_idx = idx[to_take]                                # N=1 -> row offset is 0
        cloud_flat.view(-1)[abs_idx] = True

    final = (nan_flat | cloud_flat).view(nh, nw)
    return final.numpy()


def _nan_patch_from_avail(avail, H, W, patch=2):
    avail_grid = np.zeros(H * W, dtype=bool)
    avail_grid[avail] = True
    ag = avail_grid.reshape(H, W)
    nh, nw = H // patch, W // patch
    patch_clear = ag.reshape(nh, patch, nw, patch).all(axis=(1, 3))   # (nh,nw)
    return ~patch_clear                                              # nan_patch


def cmvit_is_sensor(avail, H, W, mask_ratio, seed, patch=2, k=11):
    """REU-faithful analogue of ``orry_patch_mask(..., ratio_of='total')``.

    Returns a boolean ``is_sensor`` over ``avail`` (True = sensor). Masked available pixels
    (``~is_sensor``) are the scored queries.
    """
    nan_patch = _nan_patch_from_avail(avail, H, W, patch)
    masked_patch = cmvit_masked_patch(nan_patch, mask_ratio, seed, k)
    masked_pix = np.repeat(np.repeat(masked_patch, patch, 0), patch, 1).reshape(-1)
    is_query = masked_pix[avail]
    return ~is_query


# ── reference: CMViT's actual simulated_cloud_masking, extracted byte-for-byte ───────────

_REU_FN_CACHE = {}


def load_reu_mask_fn():
    """Extract ``simulated_cloud_masking`` verbatim from the read-only REU source and exec
    it with only {torch, F} in scope (avoids importing timm / the flash-attn monkey-patch).
    Returns the unbound function; call as ``fn(stub_self, x, imgs, mask_ratio, seed)`` where
    ``stub_self`` exposes ``patch_size``.
    """
    if "fn" in _REU_FN_CACHE:
        return _REU_FN_CACHE["fn"]
    src = _REU_FILE.read_text()
    tree = ast.parse(src)
    seg = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "simulated_cloud_masking":
            seg = ast.get_source_segment(src, node)
            break
    if seg is None:
        raise RuntimeError("simulated_cloud_masking not found in REU source")
    ns = {"torch": torch, "F": F}
    exec(textwrap.dedent(seg), ns)                     # noqa: S102 — running vendored source
    _REU_FN_CACHE["fn"] = ns["simulated_cloud_masking"]
    return _REU_FN_CACHE["fn"]


def reu_reference_masked_patch(nan_patch, mask_ratio, seed, patch=2):
    """Run CMViT's *actual* function and return its (nh, nw) bool masked_patch.

    Builds imgs=[1,1,H,W] with NaN in the patches marked by ``nan_patch`` (a whole 2x2 patch
    is NaN), which reproduces the same per-patch nan_mask CMViT would compute.
    """
    fn = load_reu_mask_fn()
    nh, nw = nan_patch.shape
    H, W = nh * patch, nw * patch
    L = nh * nw
    imgs = torch.zeros(1, 1, H, W)
    nan_pix = np.repeat(np.repeat(nan_patch, patch, 0), patch, 1)
    imgs[0, 0][torch.from_numpy(nan_pix)] = float("nan")
    x = torch.zeros(1, L, 1)                            # values irrelevant to the mask
    stub = SimpleNamespace(patch_size=patch)
    _x_vis, mask, _ids = fn(stub, x, imgs, mask_ratio, seed)
    return mask.view(nh, nw).bool().numpy()
