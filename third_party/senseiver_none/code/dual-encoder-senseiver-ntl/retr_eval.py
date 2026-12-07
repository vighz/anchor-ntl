"""dual-encoder-senseiver-ntl/retr_eval.py

**One prediction path**, shared by in-training validation (val_metric.py) and by the frozen
test protocol (scripts/retrieval_screen.py). Validation and test therefore differ only in
*which instances* they run on — never in how the model is called — so the train / val / test
R2 columns of the results table are directly comparable.

``build`` reconstructs the eval loader from the checkpoint's own hparams (the same
contract phase1_dual_encoder.build uses, extended with the retrieval keys) and asserts
``sigma_anom`` matches, so a checkpoint can never be scored against a loader it was not
trained with.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths                                              # noqa: F401,E402
from retr_loader import RetrievalLoader                   # noqa: E402
from retr_model import RetrievalSenseiver                 # noqa: E402


def loader_cfg(h, **over):
    """Eval-time data_config from a checkpoint's hparams (batch settings are irrelevant at
    eval; everything that changes the *numbers* is taken from the checkpoint)."""
    cfg = dict(data_name="columbus", batch_frames=1, batch_pixels=2048,
               space_bands=int(h.space_bands), min_avail=100, split_mode="paper_year",
               train_mask_min=0.65, train_mask_max=0.85, variant=str(h.variant),
               n_fp=int(h.n_fp), n_patch=int(h.n_patch),
               encoder_residual=bool(getattr(h, "encoder_residual", False)),
               use_date_feature=bool(getattr(h, "use_date_feature", True)),
               anchor=str(getattr(h, "anchor", "inclusive")),
               dual_encoder=bool(getattr(h, "dual_encoder", False)),
               prior_stride=int(getattr(h, "prior_stride", 1) or 1),
               e2_channels=list(getattr(h, "e2_channels", ["mean"])),
               e2_standardize=bool(getattr(h, "e2_standardize", False)),
               retr_k=int(getattr(h, "retr_k", 0) or 0),
               retr_token=str(getattr(h, "retr_token", "residual")),
               val_split=bool(getattr(h, "val_split", False)),
               seed=int(getattr(h, "seed", 0) or 0))
    cfg.update(over)
    return cfg


def build(ckpt, device, **over):
    model = RetrievalSenseiver.load_from_checkpoint(str(ckpt), map_location="cpu")
    model = model.eval().to(device)
    loader = RetrievalLoader(loader_cfg(model.hparams, **over))
    assert abs(float(loader.sigma_anom) - float(model.hparams.sigma_anom)) < 1e-6, \
        (f"sigma_anom mismatch: loader {loader.sigma_anom} vs ckpt "
         f"{model.hparams.sigma_anom} — this is not the loader the model was trained with")
    assert int(getattr(model, "retr_k", 0) or 0) == int(loader.retr_k), \
        f"retr_k mismatch: model {model.retr_k} vs loader {loader.retr_k}"
    return model, loader


def predict_fn_for(model, loader, device, pblk=8192):
    """``predict_fn(t, s_idx, q_idx) -> normalised predictions at q_idx``.

    Query pixels are processed in blocks; the sensor encoding (and the E2 prior image, if
    any) is computed once per instance. With retrieval on, the kNN tree is built once per
    instance and re-queried per block, so blocking changes nothing but memory.
    """
    from scipy.spatial import cKDTree

    @torch.no_grad()
    def predict_fn(t, s_idx, q_idx):
        t = int(t)
        sensor_in = loader.sensor_features(t, s_idx)[None].to(device)
        pimg = None
        if model.dual_encoder:
            pimg = torch.from_numpy(loader.prior_image(t))[None].to(device)
        lat = model.encode(sensor_in, pimg)
        prior = torch.from_numpy(loader.build_prior(t, s_idx, q_idx))[None]
        pe = loader.pos_encodings
        q_t = torch.as_tensor(q_idx, dtype=torch.long)
        tree = cKDTree(loader.rowcol[np.asarray(s_idx)]) if loader.retr_k else None
        out = np.empty(q_idx.size, np.float32)
        for i in range(0, q_idx.size, pblk):
            sl = slice(i, i + pblk)
            cb = pe[q_t[sl]][None].to(device)
            pb = prior[:, sl].to(device)
            if loader.retr_k:
                ni, nv, np30, ng = loader.knn_tokens(t, s_idx, q_idx[sl], tree=tree)
                tok = model.tokens_from(
                    torch.from_numpy(ni)[None].to(device),
                    torch.from_numpy(nv)[None].to(device),
                    torch.from_numpy(np30)[None].to(device),
                    torch.from_numpy(ng)[None].to(device))
                y = model.decoder_1(lat, cb, pb, tok)
            else:
                y = model.decoder_1(lat, cb, pb)
            out[i:i + cb.shape[1]] = y[0, :, 0].cpu().numpy()
        return out
    return predict_fn
