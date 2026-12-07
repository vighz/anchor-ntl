"""columbus_ntl/scattered_knn_prior.py

Per-frame kNN/IDW prior for the MASKED Columbus data.

Here the sensor set is a RANDOM subset of each frame's available pixels, so it
changes every frame/batch. ``GridKNNPrior`` (knn/knn_prior.py) precomputes neighbour
geometry ONCE against a fixed sensor set — invalid here. ``ScatteredKNNPrior`` instead
rebuilds a ``cKDTree`` per frame from that frame's sensor coordinates and computes the
SAME leakage-safe features / retrieval tokens, so the existing KNN / Gated / Retrieval
decoders (knn/knn_decoders.py) work UNCHANGED:

    features -> (n_q, 6)          [p, var_k, d1, disagree, n_eff (standardised) || raw p]
    tokens   -> (n_q, k, 1+ndim+1) [neighbour value, Δcoord..., distance]

`p` (raw, last feature column) is the IDW mean of the k nearest sensor values in the
field's value space — the additive mean the Gated/Retrieval decoders build on. Sensor
and query coords are the normalised [-1,1] grid coords (same convention as
`GridKNNPrior._grid_coords`), and queries are disjoint from sensors, so a query pixel's
own value is never used — leakage-safe by construction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_KNN = Path(__file__).resolve().parent.parent / "knn"
if str(_KNN) not in sys.path:
    sys.path.insert(0, str(_KNN))
from knn_prior import _grid_coords, N_PRIOR_FEATURES        # noqa: E402  reuse defs


class ScatteredKNNPrior:
    def __init__(self, k=64, power=2.0, log1p=False, aniso=None):
        self.k = int(k)
        self.power = float(power)
        self.log1p = bool(log1p)
        self.aniso = (np.asarray(aniso, np.float64).reshape(1, -1)
                      if aniso is not None else None)
        self.feat_mean = np.zeros(N_PRIOR_FEATURES)
        self.feat_std = np.ones(N_PRIOR_FEATURES)
        self.tok_mean = None
        self.tok_std = None

    def _scale(self, c):
        return c * self.aniso if self.aniso is not None else c

    def _compute(self, q_coords, s_coords, s_vals):
        """Per-frame reduction. Returns (feats[n_q,5], p[n_q], vv[n_q,k],
        dcoord[n_q,k,ndim], dist[n_q,k], idx[n_q,k]).  ``idx`` indexes into the sensor
        array — used by the tied-retrieval token builder to gather neighbour PE."""
        qc = self._scale(np.asarray(q_coords, np.float64))
        sc = self._scale(np.asarray(s_coords, np.float64))
        v = np.asarray(s_vals, np.float64)
        if self.log1p:
            v = np.log1p(np.clip(v, 0, None))
        kk = min(self.k, sc.shape[0])
        d, idx = cKDTree(sc).query(qc, k=kk, workers=-1)
        if kk == 1:
            d = d[:, None]; idx = idx[:, None]
        d = np.maximum(d, 1e-12)
        w = 1.0 / d ** self.power                            # (n_q, k)
        vv = v[idx]                                          # (n_q, k)
        p = (w * vv).sum(1) / w.sum(1)
        var_k = vv.var(1)
        disagree = vv.max(1) - vv.min(1)
        d1 = d[:, 0]
        n_eff = (w.sum(1) ** 2) / ((w ** 2).sum(1) + 1e-12) / max(kk, 1)
        feats = np.stack([p, var_k, d1, disagree, n_eff], -1)    # (n_q, 5)
        dcoord = sc[idx] - qc[:, None, :]                    # (n_q, k, ndim)
        return feats, p, vv, dcoord, d, idx

    def features_and_tokens(self, q_coords, s_coords, s_vals, with_tokens=False):
        """Single tree build -> standardised features (n_q,6) and optional tokens."""
        feats, p, vv, dcoord, d, idx = self._compute(q_coords, s_coords, s_vals)
        f = np.concatenate([(feats - self.feat_mean) / self.feat_std,
                            p[:, None]], -1).astype(np.float32)
        t = None
        if with_tokens:
            t = np.concatenate([vv[..., None], dcoord, d[..., None]], -1)
            if self.tok_mean is not None:
                t = (t - self.tok_mean) / self.tok_std
            t = t.astype(np.float32)
        return f, t

    def features_and_tied_tokens(self, q_coords, s_coords, s_vals):
        """Features (n_q,6) + parts for the TIED-retrieval token (prior_mode=retrieval_tied):
        ``nbr_idx`` (n_q,k) into the sensor array, and ``value_delta`` (n_q,k) =
        neighbour value − the query's IDW mean p. The loader gathers neighbour PE via
        ``nbr_idx`` and builds ``[value_delta, PE]`` tokens that share the sensor encoder."""
        feats, p, vv, dcoord, d, idx = self._compute(q_coords, s_coords, s_vals)
        f = np.concatenate([(feats - self.feat_mean) / self.feat_std,
                            p[:, None]], -1).astype(np.float32)
        value_delta = (vv - p[:, None]).astype(np.float32)   # (n_q, k) relative value
        return f, idx.astype(np.int64), value_delta

    def features(self, q_coords, s_coords, s_vals):
        return self.features_and_tokens(q_coords, s_coords, s_vals, False)[0]

    def tokens(self, q_coords, s_coords, s_vals):
        return self.features_and_tokens(q_coords, s_coords, s_vals, True)[1]

    def fit_standardizer(self, samples, with_tokens=False):
        """samples: list of (q_coords, s_coords, s_vals). Fit feature (+token) mean/std."""
        allf, allt = [], []
        for qc, sc, sv in samples:
            feats, p, vv, dcoord, d, idx = self._compute(qc, sc, sv)
            allf.append(feats)
            if with_tokens:
                allt.append(np.concatenate([vv[..., None], dcoord, d[..., None]], -1)
                            .reshape(-1, 1 + dcoord.shape[-1] + 1))
        flat = np.concatenate(allf, 0)
        self.feat_mean = flat.mean(0)
        self.feat_std = flat.std(0); self.feat_std[self.feat_std < 1e-8] = 1.0
        if with_tokens:
            tf = np.concatenate(allt, 0)
            self.tok_mean = tf.mean(0)
            self.tok_std = tf.std(0); self.tok_std[self.tok_std < 1e-8] = 1.0
        return self


def grid_coords_for(image_size):
    """Normalised [-1,1] coords of every pixel (n_pix, ndim) — matches GridKNNPrior."""
    return _grid_coords(list(image_size))


def context_vector(prior, n_prior):
    """The FiLM conditioning vector c = the standardised prior stats (leakage-safe;
    computed only from sensor values). The last column of ``prior`` is the raw additive
    baseline p and is NOT part of c. ``prior`` may be a numpy array or torch tensor."""
    return prior[..., :int(n_prior)]


# ── prior-block assembly for the baseline ablation ─────────────────────────────
# The decoder/gate reads a (n_q, n_prior+1) block: the first n_prior cols are input
# FEATURES (for the query embedding + gate), the last col is the additive BASELINE
# (ŷ = baseline + α·correction). These modes vary what fills those two slots:
#   idw           features = 5 IDW stats,            baseline = IDW mean      (n_prior 5)
#   temporal      features = 5 IDW stats,            baseline = temporal c(x) (n_prior 5)
#   temporal_plus features = 5 IDW stats + c(x),     baseline = temporal      (n_prior 6)
#   temporal_feat features = c(x) only,              baseline = temporal      (n_prior 1)
#   temporal_only features = none,                   baseline = temporal      (n_prior 0)
NPRIOR_BY_BASELINE = {"idw": 5, "temporal": 5, "temporal_plus": 6,
                      "temporal_feat": 1, "temporal_only": 0}
KNN_BASELINES = ("idw", "temporal", "temporal_plus")   # these need the IDW stat block

# backward-compat: 'temporal' was originally named 'clearsky'; map old checkpoint
# hparams so pre-rename models still load/eval.
_BASELINE_ALIASES = {"clearsky": "temporal", "clearsky_plus": "temporal_plus",
                     "clearsky_feat": "temporal_feat", "clearsky_only": "temporal_only"}


def canon_baseline(name):
    """Normalise a prior_baseline value (maps legacy clearsky* -> temporal*)."""
    return _BASELINE_ALIASES.get(str(name), str(name))


def assemble_prior(feats6, cs, baseline, cs_mean=0.0, cs_std=1.0):
    """Build the (n_q, n_prior+1) prior block for the chosen baseline mode.

    feats6 : (n_q,6) = [5 std IDW stats || raw IDW mean p]  (None if kNN not needed)
    cs     : (n_q,) raw temporal values in [0,1]            (None for 'idw')
    """
    if baseline == "idw":
        return feats6.astype(np.float32)                       # [stats5 || p_idw]
    csc = np.asarray(cs, np.float32).reshape(-1, 1)
    if baseline == "temporal":
        return np.concatenate([feats6[:, :5], csc], -1).astype(np.float32)
    cs_feat = ((csc - cs_mean) / cs_std).astype(np.float32)
    if baseline == "temporal_plus":
        return np.concatenate([feats6[:, :5], cs_feat, csc], -1).astype(np.float32)
    if baseline == "temporal_feat":
        return np.concatenate([cs_feat, csc], -1).astype(np.float32)
    if baseline == "temporal_only":
        return csc.astype(np.float32)
    raise ValueError(f"unknown prior_baseline {baseline!r}")


def build_fit_samples(data, mask, train_idx, grid_coords, n_frames=8, frac=0.5,
                      min_avail=256, seed=0):
    """Deterministic (q_coords, s_coords, s_vals) samples for standardiser fitting.

    Called IDENTICALLY by the training loader and by eval (same cached data, same
    seed) so the fitted standardiser matches — the prior features the network sees at
    test time are scaled exactly as in training.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for t in np.asarray(train_idx):
        avail = np.where(mask[int(t)].reshape(-1))[0]
        if avail.size < min_avail:
            continue
        perm = rng.permutation(avail.size)
        cut = max(1, int(round(frac * avail.size)))
        s_idx, q_idx = avail[perm[:cut]], avail[perm[cut:]]
        fv = data[int(t)].reshape(-1)
        samples.append((grid_coords[q_idx], grid_coords[s_idx], fv[s_idx]))
        if len(samples) >= n_frames:
            break
    return samples
