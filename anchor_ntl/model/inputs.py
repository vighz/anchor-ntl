"""anchor_ntl/model/inputs.py — turn a scene into ANCHOR's inputs, and predict.

For a frame t, its visible pixels ``vis`` and the hidden pixels ``hid`` to predict:

  obs_tokens(t, vis)         (n_vis, 129)  [value, position code] per visible pixel     -> E1
  prior_image(t)             (H*W, C)      standardised prior channels, every pixel     -> E2
  prior_features(t, hid)     (n_hid, F)    standardised query features (default: the 5 f_p) -> query
  p30(t, hid)                (n_hid, 1)    the strict 30-night mean (the residual anchor)
  neighbours(t, vis, hid)    K nearest visible pixels of each hidden pixel             -> local read

``predict`` runs one scene through the model in blocks of hidden pixels (the encoders run
once). Every operation mirrors the pipeline the published checkpoints were trained and
scored with, so predictions reproduce the banked test scores (tests/test_anchor_parity.py).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from anchor_ntl.data import exo_layers
from anchor_ntl.data.field_store import FieldStore
from anchor_ntl.model.anchor import Anchor, AnchorConfig
from anchor_ntl.model.blocks import fourier_positions
from anchor_ntl.model.decoder import GEO_SCALE

PRIOR_FEATURES = ("p30", "mean3x3", "std3x3", "gradmag", "p_std30")


def prior_feature_rasters(p30_hw: np.ndarray, pstd_hw: np.ndarray) -> dict[str, np.ndarray]:
    """The 5 local prior-feature maps of one frame: p30, its 3x3 box mean and sd (edges
    'nearest'), its gradient magnitude (central differences) and p_std30."""
    p30 = np.asarray(p30_hw, np.float32)
    mean3 = uniform_filter(p30, size=3, mode="nearest")
    sq3 = uniform_filter(p30 * p30, size=3, mode="nearest")
    gr, gc = np.gradient(p30)
    return {"p30": p30, "mean3x3": mean3.astype(np.float32),
            "std3x3": np.sqrt(np.maximum(sq3 - mean3 * mean3, 0.0)).astype(np.float32),
            "gradmag": np.sqrt(gr * gr + gc * gc).astype(np.float32),
            "p_std30": np.asarray(pstd_hw, np.float32)}


class AnchorInputs:
    def __init__(self, store: FieldStore, cfg: AnchorConfig):
        self.store, self.cfg = store, cfg
        self.H, self.W = store.shape
        assert (self.H, self.W) == (cfg.height, cfg.width), "grid does not match the model"
        self.positions = fourier_positions(self.H, self.W, cfg.pos_bands)       # CPU, float32
        self.rowcol = np.stack([np.arange(self.H * self.W) // self.W,
                                np.arange(self.H * self.W) % self.W], 1).astype(np.float32)
        self.fp_mean = np.asarray(cfg.fp_mean, np.float32)
        self.fp_std = np.asarray(cfg.fp_std, np.float32)
        self._raster_cache = (None, None)

    def _rasters(self, t):
        if self._raster_cache[0] != t:
            s = self.store
            self._raster_cache = (t, prior_feature_rasters(
                np.asarray(s.p30[t]), np.asarray(s.p_std[t])))
        return self._raster_cache[1]

    def obs_tokens(self, t, vis):
        v = torch.from_numpy(self.store.frame(t))
        idx = torch.as_tensor(vis, dtype=torch.long)
        return torch.cat([v[idx][:, None], self.positions[idx]], dim=-1)

    def plane(self, t, name):
        """One standardised (H*W,) map: an f_p raster of frame t, or a static daytime plane."""
        if exo_layers.is_exo(name):
            return exo_layers.plane(self.store.city, name)
        i = PRIOR_FEATURES.index(name)
        return ((self._rasters(t)[name].reshape(-1) - self.fp_mean[i]) / self.fp_std[i]
                ).astype(np.float32)

    def prior_image(self, t):
        return np.stack([self.plane(t, name) for name in self.cfg.prior_channels], axis=1)

    def prior_features(self, t, hid):
        names = self.cfg.query_features
        if names is None:
            r = self._rasters(t)
            raw = np.stack([r[name].reshape(-1)[hid] for name in PRIOR_FEATURES], 1)
            return ((raw.astype(np.float32) - self.fp_mean) / self.fp_std).astype(np.float32)
        if not names:
            return np.zeros((np.asarray(hid).size, 0), np.float32)
        return np.stack([self.plane(t, name)[hid] for name in names], 1)

    def p30(self, t, hid):
        return np.asarray(self.store.p30[t]).reshape(-1)[hid][:, None].astype(np.float32)

    def neighbours(self, t, vis, hid, tree=None):
        """(idx, value, p30, geo) of each hidden pixel's K nearest visible pixels; geo =
        [dy, dx, dist] / 32 px. With fewer than K visible pixels the nearest one repeats."""
        k = int(self.cfg.retrieval_k)
        vis, hid = np.asarray(vis), np.asarray(hid)
        k_eff = min(k, vis.size)
        tree = cKDTree(self.rowcol[vis]) if tree is None else tree
        dist, loc = tree.query(self.rowcol[hid], k=k_eff)
        if k_eff == 1:
            dist, loc = dist[:, None], loc[:, None]
        if k_eff < k:
            dist = np.concatenate([dist, np.repeat(dist[:, :1], k - k_eff, 1)], 1)
            loc = np.concatenate([loc, np.repeat(loc[:, :1], k - k_eff, 1)], 1)
        idx = vis[loc].astype(np.int64)
        value = self.store.frame(t)[idx].astype(np.float32)
        p30 = np.asarray(self.store.p30[t]).reshape(-1)[idx].astype(np.float32)
        d_rc = self.rowcol[idx] - self.rowcol[hid][:, None, :]
        geo = np.concatenate([d_rc, dist[..., None].astype(np.float32)], -1).astype(np.float32)
        return idx, value, p30, geo / GEO_SCALE

    @staticmethod
    def tokens(model: Anchor, idx, value, p30, geo):
        """(B, nq, K, 134) torch tokens [value, p30, value - p30, position code, geo]."""
        v, p = value.unsqueeze(-1), p30.unsqueeze(-1)
        return torch.cat([v, p, v - p, model.positions[idx], geo], dim=-1)


@torch.no_grad()
def predict(model: Anchor, inputs: AnchorInputs, t: int, vis, hid, block: int = 8192):
    """Normalised predictions (n_hid,) for frame t's hidden pixels ``hid``."""
    dev = next(model.parameters()).device
    model.eval()
    t = int(t)
    latent = model.encode(inputs.obs_tokens(t, vis)[None].to(dev),
                          torch.from_numpy(inputs.prior_image(t))[None].to(dev))
    hid = np.asarray(hid)
    fp = torch.from_numpy(inputs.prior_features(t, hid))[None] if model.cfg.n_prior_features else None
    p30 = torch.from_numpy(inputs.p30(t, hid))[None]
    tree = cKDTree(inputs.rowcol[np.asarray(vis)]) if model.cfg.retrieval_k else None
    out = np.empty(hid.size, np.float32)
    for i in range(0, hid.size, block):
        sl = slice(i, i + block)
        q = torch.as_tensor(hid[sl], dtype=torch.long)[None].to(dev)
        tok = None
        if tree is not None:
            tok = AnchorInputs.tokens(model, *(torch.from_numpy(a)[None].to(dev) for a in
                                               inputs.neighbours(t, vis, hid[sl], tree)))
        y = model.decode(latent, q, None if fp is None else fp[:, sl].to(dev),
                         p30[:, sl].to(dev), tok)["y"]
        out[sl] = y[0, :, 0].cpu().numpy()
    return out
