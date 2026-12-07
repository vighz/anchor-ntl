"""
knn/knn_prior.py

kNN/IDW prior for the ORIGINAL (gridded) Senseiver data.

On gridded data the "context" is a fixed set of sensor pixels whose VALUES change
per frame. So the neighbour geometry is fixed and can be precomputed ONCE: for
every query pixel we store its k nearest sensors (indices, distances, IDW
weights, relative coords). Per frame we just gather the sensor values and reduce.

This is the gridded analogue of the CPT leakage-safe prior: it uses ONLY sensor
values (the given inputs) to predict the field at a query pixel, never the query's
true value — so it is leakage-safe by construction (no "borehole groups" needed;
the only optional exclusion is dropping a sensor that coincides with the query).

Per query pixel it emits, in the field's value space:
    p         IDW-weighted mean of the k nearest sensor values   (per frame)
    var_k     variance of the k nearest sensor values            (per frame)
    d1        distance to the nearest sensor                     (fixed)
    disagree  max - min of the k nearest sensor values           (per frame)
    n_eff     effective neighbour count (Σw)²/Σw² / k            (fixed)

NOTE (multi-channel im_ch>1): the scalar prior uses channel 0 by default; extend
`_reduce` if you need a per-channel prior.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

N_PRIOR_FEATURES = 5  # [p, var_k, d1, disagree, n_eff]


def _grid_coords(image_size):
    """Normalised [-1,1] coordinate of every pixel; returns (n_pix, ndim)."""
    axes = [np.linspace(-1.0, 1.0, s, dtype=np.float64) for s in image_size]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.reshape(-1) for m in mesh], axis=-1)   # (n_pix, ndim)


class GridKNNPrior:
    """Precomputed pixel→sensor neighbour map + per-frame IDW reduction.

    Parameters
    ----------
    image_size : list[int]   spatial grid shape (e.g. [180,360] or [D,H,W]).
    sensor_flat_idx : np.ndarray  flat pixel indices of the sensors.
    k : int                  neighbours per query pixel.
    aniso : list[float]|None per-axis distance scaling (the kNN analogue of the
                             per-axis Fourier tuning). None = isotropic.
    power : float            IDW exponent.
    log1p : bool             compute the prior on log1p(values) (set True for
                             right-skewed fields; matches the CPT finding).
    """

    def __init__(self, image_size, sensor_flat_idx, k=64, aniso=None,
                 power=2.0, log1p=False, avail_idx=None, with_tokens=True):
        self.image_size = list(image_size)
        self.ndim = len(self.image_size)
        self.k = int(k)
        self.power = float(power)
        self.log1p = bool(log1p)
        self.sensor_flat_idx = np.asarray(sensor_flat_idx).reshape(-1)

        coords = _grid_coords(self.image_size)                # (n_pix_total, ndim)
        if aniso is not None:
            scale = np.asarray(aniso, dtype=np.float64).reshape(1, -1)
            coords = coords * scale
        sens_coords = coords[self.sensor_flat_idx]            # (n_sensors, ndim)

        # Restrict the neighbour precompute to a subset of query pixels (e.g.
        # pix_avail) so large 3D grids don't blow up memory. Every batch/eval only
        # ever queries pix_avail, so this is EXACT, not an approximation. A
        # flat->row lookup maps an original flat pixel index to its row here.
        if avail_idx is None:
            q_coords = coords
            self._row_of = None                               # identity mapping
        else:
            avail_idx = np.asarray(avail_idx).reshape(-1)
            q_coords = coords[avail_idx]
            self._row_of = np.full(coords.shape[0], -1, dtype=np.int64)
            self._row_of[avail_idx] = np.arange(avail_idx.shape[0])

        kk = min(self.k, len(self.sensor_flat_idx))
        tree = cKDTree(sens_coords)
        d, idx = tree.query(q_coords, k=kk, workers=-1)       # neighbours per query pixel
        if kk == 1:
            d = d[:, None]; idx = idx[:, None]
        d = np.maximum(d, 1e-12)
        self.nbr_idx = idx.astype(np.int64)                   # (n_q, k) -> sensor array
        self.nbr_dist = d.astype(np.float64)
        self.nbr_w = (1.0 / d ** self.power)
        # relative coords (sensor - pixel) -> retrieval tokens only; this is the
        # dominant memory term in 3D, so skip it when tokens aren't used (gate).
        self.nbr_dcoord = ((sens_coords[self.nbr_idx] - q_coords[:, None, :]).astype(np.float64)
                           if with_tokens else None)          # (n_q, k, ndim)
        # fixed-geometry stats (row-indexed)
        self.d1_all = self.nbr_dist[:, 0]
        w = self.nbr_w
        self.n_eff_all = (w.sum(1) ** 2) / ((w ** 2).sum(1) + 1e-12) / max(kk, 1)

        self.feat_mean = np.zeros(N_PRIOR_FEATURES)
        self.feat_std = np.ones(N_PRIOR_FEATURES)
        self.tok_mean = None
        self.tok_std = None

    # ── per-frame feature computation ──────────────────────────────────────
    def _rows(self, pixels):
        """Map flat pixel indices -> rows in the (possibly restricted) nbr_* arrays."""
        return pixels if self._row_of is None else self._row_of[pixels]

    def _sensor_vals(self, sensor_values):
        """(B, n_sensors, im_ch) -> (B, n_sensors) scalar (channel 0), optional log1p."""
        v = np.asarray(sensor_values)
        if v.ndim == 3:
            v = v[..., 0]
        return np.log1p(np.clip(v, 0, None)) if self.log1p else v

    def raw_features(self, pixels, sensor_values):
        """Un-standardised features. Returns (feats[B,n_pix,5], p_raw[B,n_pix])."""
        v = self._sensor_vals(sensor_values)                  # (B, n_sensors)
        rows = self._rows(pixels)
        idx = self.nbr_idx[rows]                              # (n_pix, k)
        w = self.nbr_w[rows]                                  # (n_pix, k)
        vv = v[:, idx]                                        # (B, n_pix, k)
        wsum = w.sum(1)                                       # (n_pix,)
        p = (w[None] * vv).sum(-1) / wsum[None]               # (B, n_pix)
        var_k = vv.var(axis=-1)
        disagree = vv.max(axis=-1) - vv.min(axis=-1)
        d1 = np.broadcast_to(self.d1_all[rows], p.shape)
        n_eff = np.broadcast_to(self.n_eff_all[rows], p.shape)
        feats = np.stack([p, var_k, d1, disagree, n_eff], axis=-1)  # (B,n_pix,5)
        return feats, p

    def features(self, pixels, sensor_values):
        """Standardised (B, n_pix, 6) block: [5 std feats || raw p]."""
        feats, p = self.raw_features(pixels, sensor_values)
        feats_std = (feats - self.feat_mean) / self.feat_std
        return np.concatenate([feats_std, p[..., None]], axis=-1).astype(np.float32)

    def tokens(self, pixels, sensor_values):
        """Retrieval tokens (B, n_pix, k, 1+ndim+1) = [val, Δcoord..., dist], std."""
        v = self._sensor_vals(sensor_values)
        rows = self._rows(pixels)
        idx = self.nbr_idx[rows]
        vv = v[:, idx][..., None]                             # (B,n_pix,k,1)
        B = vv.shape[0]
        dcoord = np.broadcast_to(self.nbr_dcoord[rows][None],
                                 (B,) + self.nbr_dcoord[rows].shape)
        dist = np.broadcast_to(self.nbr_dist[rows][None, ..., None],
                               (B,) + self.nbr_dist[rows].shape + (1,))
        tok = np.concatenate([vv, dcoord, dist], axis=-1).astype(np.float32)
        if self.tok_mean is not None:
            tok = (tok - self.tok_mean) / self.tok_std
        return tok.astype(np.float32)

    # ── standardiser fitting (call once on a sample of frames/pixels) ──────
    def fit_standardizer(self, pixels, sensor_values, with_tokens=False):
        feats, _ = self.raw_features(pixels, sensor_values)
        flat = feats.reshape(-1, N_PRIOR_FEATURES)
        self.feat_mean = flat.mean(0)
        self.feat_std = flat.std(0); self.feat_std[self.feat_std < 1e-8] = 1.0
        if with_tokens:
            tok = self.tokens(pixels, sensor_values)
            tf = tok.reshape(-1, tok.shape[-1])
            self.tok_mean = tf.mean(0)
            self.tok_std = tf.std(0); self.tok_std[self.tok_std < 1e-8] = 1.0
        return self
