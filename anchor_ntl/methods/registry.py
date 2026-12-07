"""anchor_ntl/methods/registry.py — one interface for every gap-filling method.

A method is registered with a builder. The builder returns a predictor:

    predictor(t, visible_idx, hidden_idx, mask_seed) -> radiance at hidden_idx (np.float32)

  t            frame index into the city's FieldStore
  visible_idx  flat indices of the pixels the method may look at tonight
  hidden_idx   flat indices to predict (the scored pixels)
  mask_seed    the cloud-mask seed of this test case (only CMViT needs it, to rebuild its
               patch mask exactly)

Information contract (PROTOCOL_FREEZE.md §3): a method may use tonight's visible pixels and
anything from strictly earlier nights. Methods that also look at later nights must say so
in ``uses_future`` and are reported as such.

Adding a method: see docs/ADDING_A_METHOD.md. In short, write a builder, decorate it with
``@register(...)``, and score it with ``python -m anchor_ntl.eval.cmvit_test --method <name>``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from anchor_ntl.config import PROJ
from anchor_ntl.data.field_store import FieldStore

CHECKPOINTS = PROJ / "checkpoints"


@dataclass
class Method:
    name: str
    label: str
    kind: str                      # "ours" | "learned baseline" | "classical baseline" | "reference"
    builder: Callable
    uses_future: bool = False
    seeded: bool = False           # several trained seeds (pass --seed)
    notes: str = ""
    options: dict = field(default_factory=dict)


REGISTRY: dict[str, Method] = {}


def register(name, label, kind, uses_future=False, seeded=False, notes=""):
    def deco(builder):
        if name in REGISTRY:
            raise ValueError(f"method {name!r} registered twice")
        REGISTRY[name] = Method(name, label, kind, builder, uses_future, seeded, notes)
        return builder
    return deco


def get(name: str) -> Method:
    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; registered: {sorted(REGISTRY)}")
    return REGISTRY[name]


# ── ours ─────────────────────────────────────────────────────────────────────────────
# "anchor" is ANCHOR-B01, the earlier 307K-parameter model. The paper's ANCHOR (33,843 parameters) is
# scored with ANCHOR_improved/scripts/score_checkpoint.py; see README.md.
@register("anchor", "ANCHOR-B01 (earlier retrieval dual-encoder Senseiver; not the paper model)", "ours", seeded=True,
          notes="checkpoints/anchor/seed<k>.pt; RESULTS: fusion-prior-ablation-ntl Table 1g")
def _anchor(store: FieldStore, device="cpu", seed=0, checkpoint=None):
    from anchor_ntl.model.checkpoint import load
    from anchor_ntl.model.inputs import AnchorInputs, predict
    model, _ = load(checkpoint or CHECKPOINTS / "anchor" / f"seed{seed}.pt", device)
    inputs = AnchorInputs(store, model.cfg)

    def predictor(t, vis, hid, mask_seed=None):
        return store.radiance(predict(model, inputs, t, vis, hid)).astype(np.float32)
    return predictor


@register("anchor_distmatch", "ANCHOR + city normalisation (dist match), zero-shot", "ours",
          seeded=True, notes="anchor_ntl/data/dist_match.py; the analogue of CMViT's city mean/std")
def _anchor_distmatch(store: FieldStore, device="cpu", seed=0, checkpoint=None):
    from anchor_ntl.data.dist_match import DistMatchedStore
    from anchor_ntl.model.checkpoint import load
    from anchor_ntl.model.inputs import AnchorInputs, predict
    model, _ = load(checkpoint or CHECKPOINTS / "anchor" / f"seed{seed}.pt", device)
    mapped = DistMatchedStore(store.city)
    inputs = AnchorInputs(mapped, model.cfg)

    def predictor(t, vis, hid, mask_seed=None):
        return store.radiance(mapped.unmap(predict(model, inputs, t, vis, hid))).astype(np.float32)
    return predictor


# ── reference rows (no network) ────────────────────────────────────────────────────────
@register("prior", "30-night average alone (strict, no network)", "reference")
def _prior(store: FieldStore, device="cpu"):
    def predictor(t, vis, hid, mask_seed=None):
        return store.radiance(np.asarray(store.p30[int(t)]).reshape(-1)[hid]).astype(np.float32)
    return predictor


@register("nasa30", "NASA temporal fill (shipped 30-night mean, as in the CMViT paper)",
          "classical baseline", notes="test frames only")
def _nasa30(store: FieldStore, device="cpu"):
    layer = store.nasa30_test()

    def predictor(t, vis, hid, mask_seed=None):
        return layer[int(t)][hid].astype(np.float32)
    return predictor


# ── CMViT, the paper's model, with its own code and weights ───────────────────────────
# All four released Columbus checkpoints. Ablation checkpoints follow the rule that picked
# 924: the first save after the run's test-loss minimum (losses.txt; epochs 1285 / 1840).
CMVIT_FT = {"phoenix": "Phoenix", "paris": "Paris", "xian": "Xi'an"}   # released fine-tunes (DFW diverged)


def _cmvit(store: FieldStore, device="cpu", folder="CMViT_NTL_twoin_v1_0.75", epoch=924,
           single_input=False, finetune=False):
    import torch
    from anchor_ntl.masks.cmvit_mask import masked_patches, nan_patches
    from anchor_ntl.methods import cmvit_released as cr
    if finetune:
        if store.city not in CMVIT_FT:
            raise ValueError(f"no released CMViT fine-tune for {store.city}")
        folder, epoch = f"{folder}_{CMVIT_FT[store.city]}", 999
    if single_input:                                   # spatial-only: tonight's image only
        import models_CloudMask_ViT as M1              # REU, read-only (path set by cmvit_released)
        ck = torch.load(cr.MODELS / folder / f"checkpoint-{epoch}.pth", map_location="cpu",
                        weights_only=False)
        model = M1.mae_vit_NTL()
        model.load_state_dict(ck["model"], strict=True)
        model = model.to(device).eval()
        args = vars(ck["args"]) if not isinstance(ck["args"], dict) else ck["args"]
        mu, sd = args.get("global_mean", cr.COLUMBUS_NORM[0]), args.get("global_std", cr.COLUMBUS_NORM[1])
    else:
        model, (mu, sd), _, _ = cr.load(folder, epoch, device)
    x2 = store.nasa30_test()
    H, W = store.shape
    p = model.patch_size

    def forced(x, imgs, mask_ratio, seed=33, pixel_coord=None):
        # the stored test mask instead of the model's own device-dependent RNG draw
        n, L, D = x.shape
        m = model._forced[0]
        ids = torch.arange(L, device=x.device)
        keep, hidden = ids[m == 0], ids[m == 1]
        restore = torch.argsort(torch.cat([keep, hidden]))
        return x[:, keep], model._forced.float(), restore[None]
    model.simulated_cloud_masking = forced

    @torch.no_grad()
    def predictor(t, vis, hid, mask_seed):
        t = int(t)
        avail = store.available(t)
        mp = masked_patches(nan_patches(avail, H, W, p), 0.75, int(mask_seed))
        pix = np.repeat(np.repeat(mp, p, 0), p, 1).reshape(-1)
        assert pix[hid].all() and not pix[vis].any(), "test mask does not match its seed"
        model._forced = torch.from_numpy(mp.reshape(1, -1)).to(device)
        x1 = store.radiance(store.frame(t)).astype(np.float32)
        x1[~np.asarray(store.mask[t]).reshape(-1)] = np.nan
        if single_input:
            imgs = ((x1 - mu) / sd).reshape(1, 1, H, W)
        else:
            imgs = np.stack([(x1 - mu) / sd, (x2[t] - mu) / sd]).reshape(1, 2, H, W)
        _, pred, _ = model(torch.from_numpy(imgs).float().to(device), 0.75, seed=int(mask_seed))
        return (model.unpatchify(pred)[0, 0].cpu().numpy().reshape(-1) * sd + mu)[hid]
    return predictor


for _name, _label, _kw, _notes in [
        ("cmvit924", "CMViT (published checkpoint 924)", {},
         "the paper's model; REU-2025-Orry-main weights + model code, read-only; x2 = shipped 30-night mean"),
        ("cmvit4999", "CMViT, end of training (checkpoint 4999)", {"epoch": 4999},
         "sensitivity row: last saved epoch instead of the published one"),
        ("cmvit_randmask", "CMViT, random-mask ablation (checkpoint 1299)",
         {"folder": "CMViT_random_mask", "epoch": 1299}, "the paper's Fig. 4 ablation (paper 0.844)"),
        ("cmvit_ft", "CMViT fine-tuned on the city (released checkpoint 999)", {"finetune": True},
         "Phoenix / Paris / Xi'an only (paper p.16), warm-started from 924; city mean/std from its args"),
        ("cmvit_spatialonly", "CMViT, spatial-only ablation (checkpoint 1849)",
         {"folder": "Baseline_MAE_Trained", "epoch": 1849, "single_input": True},
         "the paper's Fig. 4 ablation, no 30-night input (paper 0.771)")]:
    register(_name, _label, "learned baseline", notes=_notes)(
        lambda store, device="cpu", _kw=_kw: _cmvit(store, device, **_kw))


# ── CRYSTAL (classical spatio-temporal gap filling, the authors' code) ────────────────
CRYSTAL_STACK = PROJ / "data_products" / "crystal" / "columbus_stack.npz"


def _crystal(store: FieldStore, device="cpu", variant="published"):
    """CRYSTAL (REU-2025-Orry-main/CRYSTAL_Code/crystal.py, unmodified; apply_crystal.py
    parameters). ``published``: a calendar-year stack, so references may be later nights;
    ``pastonly``: the 365 days ending at the target night. Unfilled pixels come back NaN and
    are left out of the score (CRYSTAL is scored on the pixels it fills). Columbus only;
    about 86 CPU-seconds per case."""
    import sys
    from anchor_ntl.config import READONLY
    code = str(READONLY["orry"] / "CRYSTAL_Code")
    if code not in sys.path:
        sys.path.insert(0, code)
    import crystal
    crystal.tqdm = lambda x=None, *a, **k: (x if x is not None else [])
    if store.city != "columbus":
        raise ValueError("the CRYSTAL stack exists for Columbus only")
    z = np.load(CRYSTAL_STACK)
    dates, ntl_all, qf_all = z["dates"].astype(str), z["ntl"], z["qf"]
    pos = {int(f): i for i, f in enumerate(z["frame_idx"])}
    maps = {k: z[k] for k in ("class_2024", "class_2025", "class_past")}

    def predictor(t, vis, hid, mask_seed=None):
        i = pos[int(t)]
        if variant == "published":
            yr = dates[i][:4]
            bands, cmap = np.where(np.char.startswith(dates, yr))[0], maps["class_" + yr]
        else:
            lo = str(np.datetime64(dates[i]) - np.timedelta64(365, "D"))
            bands, cmap = np.where((dates >= lo) & (dates <= dates[i]))[0], maps["class_past"]
        bt = int(np.where(bands == i)[0][0])
        ntl = ntl_all[bands].copy()
        ntl[bt].reshape(-1)[hid] = np.nan                      # hide the truth
        dmask = crystal.mask_mostly_cloudy_img(
            crystal.add_outlier_to_dailymask(ntl, qf_all[bands].copy(), t=2), pct=0.8)
        dmask[bt].reshape(-1)[hid] = 3                         # pixels to estimate
        out = crystal.crystal_multi_input(ntl, cmap, bt, dmask, similar_pix_num_min=7,
                                          max_windowsize=0.3, input_imgs_n=5)
        pred = out[0].reshape(-1)[hid].astype(np.float32)
        if np.isfinite(pred).sum() < 8:                        # too few filled: no score
            pred[:] = np.nan
        return pred
    return predictor


register("crystal_published", "CRYSTAL, as published (references may be later nights)",
         "classical baseline", uses_future=True,
         notes="data_products/crystal/columbus_stack.npz; Columbus only")(
    lambda store, device="cpu": _crystal(store, device, "published"))
register("crystal_pastonly", "CRYSTAL, past nights only", "classical baseline",
         notes="data_products/crystal/columbus_stack.npz; Columbus only")(
    lambda store, device="cpu": _crystal(store, device, "pastonly"))
