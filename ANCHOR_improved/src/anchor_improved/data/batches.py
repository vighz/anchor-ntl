"""anchor_improved/data/batches.py — scene -> model inputs, for training, validation and test.

One *case* = (target frame t, visible flat indices, hidden flat indices). ``SceneBuilder.build``
turns a case into a dict of numpy arrays:

  vals, masks   (T, H, W)   E1 frames: [t (visible pixels only), t-1d, ...] or past-only
                            [t-1d, ...]; missing = mask 0 (values 0 are NOT used as data)
  offsets       (T,)        day offset of each frame (0, -1, ...)
  frame_cal     (T, 4)      annual/weekly calendar of each frame date
  p30map        (H, W)      the ANCHOR prior (normalised): strict P30 by default, or the
                            auxiliary prior named by data.prior (the key keeps its old name)
  p2map, p2q    (H, W), (nq, 1)  second prior (data.prior2), when set; nbr_p2 at neighbours
  aux           (C, H, W)   E2 channels (standardised), if any
  early         (C', H, W)  early-concat channels for E1 (C06 only)
  query         (nq,)       hidden flat indices to predict
  p30q          (nq, 1)     P30 at the queries (the output anchor)
  p30z          (nq, 1)     standardised P30 at the queries (scalar-MLP input, C02)
  truth         (nq, 1)     normalised truth (training / validation loss only)
  tfeat         (Ft,)       target-date calendar features
  wq            (nq, Fw)    weather / QA covariates at the queries
  nbr_*         (nq, K)     retrieval: idx, value, p30, dt, quality, valid

Leakage guards (asserted, tests/test_masked_target_never_input.py): hidden pixels are zeroed
and unmasked in the target frame; the retrieval index is built from visible target pixels
(and, for t7, from strictly earlier nights) only; P30 / aux of night t use nights < t only.

Paper model (S20E2s): T = 7 calendar nights with the target night present (past_only false);
p30map = the strict P30; early = [standardised P30] and aux = [standardised P30] (E2); no
tfeat and no wq; neighbours = the 32 nearest VISIBLE target-night pixels by pixel-index
distance (cKDTree), with the fields of retrieval_kind resid_rawy. p30z is built but not read.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from anchor_improved.data import time_features
from anchor_improved.data.features import FeatureSet, QueryCovariates, expand
from anchor_improved.data.priors import PriorBank
from anchor_improved.data.store import CityData
from anchor_improved.paths import use_anchor_ntl

use_anchor_ntl()
from anchor_ntl.masks.cmvit_mask import is_visible  # noqa: E402  (established mask generator)


class SceneBuilder:
    def __init__(self, city: CityData, cfg, stats: dict | None = None):
        self.c, self.cfg = city, cfg
        d = cfg.data
        self.T, self.past_only = int(d.frames), bool(d.past_only)
        self.rkind, self.K = d.retrieval_kind, int(d.retrieval_k)
        self.lam = float(d.retrieval_lambda_px_per_day)
        stats = stats or {}
        fit_n = int(d.get("feature_fit_nights", 48))
        # data.radiance_norm = city (CMViT-style): every radiance-valued model input (E1 frames, the
        # E1 prior map, retrieval values / priors, P30 feature channels, p30z) is z-scored with the
        # city's radiance (mean, sd); the output anchor p30q, truth and the loss stay in store space
        # and the head's residual scale follows the city sd (models/head.py). Stats travel in
        # stats()["rnorm"], so a checkpoint's stats = Columbus norm, stats=None = the city's own.
        self.rnorm = None
        if d.get("radiance_norm", "fixed") == "city":
            self.rnorm = tuple(stats["rnorm"]) if stats.get("rnorm") else city.radiance_stats()
        self.aux = FeatureSet(city, expand(d.e2_channels), stats.get("aux"), fit_nights=fit_n) \
            if cfg.model.e2.enabled else None
        self.early = FeatureSet(city, expand(d.early_concat_channels), stats.get("early"), fit_nights=fit_n) \
            if d.early_concat_channels else None
        if self.rnorm is not None:
            for fs, key in ((self.aux, "aux"), (self.early, "early")):
                if fs is not None and stats.get(key) is None and "p30" in fs.stats:
                    fs.stats["p30"] = self.rnorm
        self.wq = QueryCovariates(city, expand(d.weather_features), stats.get("weather")) \
            if d.weather_features else None
        self.tgroups = list(d.time_features)
        self.prior = PriorBank(city, d.get("prior", "p30"))
        p2 = d.get("prior2", "none")
        self.prior2 = PriorBank(city, p2) if p2 != "none" else None
        tr = city.split["train"][:: max(1, city.split["train"].size // 64)]
        v = np.concatenate([self.prior(int(t)).reshape(-1) for t in tr])
        self.p30_stats = stats.get("p30z", (float(v.mean()), float(v.std() + 1e-6)))
        if self.rnorm is not None:
            self.p30_stats = self.rnorm
        H, W = city.H, city.W
        self.rowcol = np.stack(np.divmod(np.arange(H * W), W), 1).astype(np.float32)
        self.strict_cache = (None, None)

    def stats(self) -> dict:
        out = {"aux": self.aux.stats if self.aux else None,
               "early": self.early.stats if self.early else None,
               "weather": self.wq.stats if self.wq else None,
               "p30z": self.p30_stats}
        if self.rnorm is not None:
            out["rnorm"] = self.rnorm
        return out

    # ── retrieval ───────────────────────────────────────────────────────────────────
    def _strict(self, t):
        if self.strict_cache[0] != t:
            self.strict_cache = (t, self.c.qf_plane("strict", t).reshape(-1))
        return self.strict_cache[1]

    def neighbours(self, t, vis, hid, hist_idx=None, hist_off=None):
        """K nearest legal observations of each hidden pixel. Returns dict of (nq, K)."""
        K, nq = self.K, hid.size
        out = {"nbr_idx": np.zeros((nq, K), np.int64), "nbr_val": np.zeros((nq, K), np.float32),
               "nbr_p30": np.zeros((nq, K), np.float32), "nbr_dt": np.zeros((nq, K), np.float32),
               "nbr_q": np.zeros((nq, K), np.float32), "nbr_valid": np.zeros((nq, K), bool)}
        if self.prior2 is not None:
            out["nbr_p2"] = np.zeros((nq, K), np.float32)
        p30_t = self.prior(t).reshape(-1)
        if self.rkind == "t7":
            pts, vals, qual, dts, idxs = [], [], [], [], []
            frames = [] if self.past_only else [(t, 0.0, vis)]
            for f, off in zip(hist_idx, hist_off):
                if f < 0 or off == 0:
                    continue
                frames.append((int(f), float(-off), self.c.available(int(f))))
            for f, dt, ii in frames:
                if ii.size == 0:
                    continue
                pts.append(np.concatenate([self.rowcol[ii], np.full((ii.size, 1), self.lam * dt, np.float32)], 1))
                vals.append(self.c.frame(f).reshape(-1)[ii])
                qual.append(self._strict(f)[ii] if f == t else self.c.qf_plane("strict", f).reshape(-1)[ii])
                dts.append(np.full(ii.size, dt, np.float32))
                idxs.append(ii)
            if not pts:
                return out
            P = np.concatenate(pts)
            V, Q, D, I = (np.concatenate(a) for a in (vals, qual, dts, idxs))
            q = np.concatenate([self.rowcol[hid], np.zeros((nq, 1), np.float32)], 1)
            k = min(K, P.shape[0])
            _, loc = cKDTree(P).query(q, k=k)
            loc = loc.reshape(nq, k)
            out["nbr_idx"][:, :k], out["nbr_val"][:, :k] = I[loc], V[loc]
            out["nbr_dt"][:, :k], out["nbr_q"][:, :k] = D[loc], Q[loc]
        else:
            if vis.size == 0:
                return out
            k = min(K, vis.size)
            _, loc = cKDTree(self.rowcol[vis]).query(self.rowcol[hid], k=k)
            loc = loc.reshape(nq, k)
            I = vis[loc]
            out["nbr_idx"][:, :k] = I
            out["nbr_val"][:, :k] = self.c.frame(t).reshape(-1)[I]
            out["nbr_q"][:, :k] = self._strict(t)[I]
        out["nbr_p30"][:, :k] = p30_t[out["nbr_idx"][:, :k]]
        if self.prior2 is not None:
            out["nbr_p2"][:, :k] = self.prior2(t).reshape(-1)[out["nbr_idx"][:, :k]]
        out["nbr_valid"][:, :k] = True
        return out

    # ── one case ────────────────────────────────────────────────────────────────────
    def build(self, t: int, vis: np.ndarray, hid: np.ndarray, with_truth=True) -> dict:
        c, H, W = self.c, self.c.H, self.c.W
        t = int(t)
        vis, hid = np.asarray(vis, np.int64), np.asarray(hid, np.int64)
        hidx, offs = c.history(t, self.T, self.past_only)
        vals = np.zeros((self.T, H * W), np.float32)
        masks = np.zeros((self.T, H * W), np.float32)
        for i, f in enumerate(hidx):
            if f < 0:
                continue
            if f == t:                                   # target night: visible pixels only
                assert not self.past_only
                vals[i, vis] = c.frame(t).reshape(-1)[vis]
                masks[i, vis] = 1.0
            else:
                m = c.valid(f).reshape(-1)
                vals[i, m] = c.frame(f).reshape(-1)[m]
                masks[i] = m
        if not self.past_only:
            assert hidx[0] == t and masks[0, hid].sum() == 0, "hidden target pixel leaked into E1"
        p30map = self.prior(t)
        out = {"vals": vals.reshape(self.T, H, W), "masks": masks.reshape(self.T, H, W),
               "offsets": offs, "p30map": p30map, "query": hid,
               "frame_cal": np.stack([time_features.frame_calendar(c.dates[f]) if f >= 0 else
                                      np.zeros(4, np.float32) for f in hidx]),
               "p30q": p30map.reshape(-1)[hid][:, None]}
        if self.prior2 is not None:
            out["p2map"] = self.prior2(t)
            out["p2q"] = out["p2map"].reshape(-1)[hid][:, None]
        m, s = self.p30_stats
        out["p30z"] = ((out["p30q"] - m) / s).astype(np.float32)
        if with_truth:
            out["truth"] = c.frame(t).reshape(-1)[hid][:, None]
        if self.aux is not None:
            out["aux"] = self.aux.stack(t)
        if self.early is not None:
            out["early"] = self.early.stack(t)
        if self.tgroups:
            out["tfeat"] = time_features.features(c.dates[t], self.tgroups)
        if self.wq is not None:
            out["wq"] = self.wq(t, hid)
        if self.rkind != "none":
            out.update(self.neighbours(t, vis, hid, hidx, offs))
            if self.rkind != "t7":
                assert not np.isin(out["nbr_idx"][out["nbr_valid"]], hid).any(), "hidden pixel retrieved"
        if self.rnorm is not None:                       # model inputs in city z units (p30z done above)
            mu, sd = self.rnorm
            out["vals"] = np.where(out["masks"] > 0, (out["vals"] - mu) / sd, 0.0).astype(np.float32)
            out["p30map"] = ((out["p30map"] - mu) / sd).astype(np.float32)
            if "nbr_val" in out:
                nv = out["nbr_valid"]
                out["nbr_val"] = np.where(nv, (out["nbr_val"] - mu) / sd, 0.0).astype(np.float32)
                out["nbr_p30"] = np.where(nv, (out["nbr_p30"] - mu) / sd, 0.0).astype(np.float32)
        return out


class TrainScenes:
    """Training batch ``idx`` of epoch ``epoch``: the established recipe (3 nights, CMViT masks
    hiding U(0.65, 0.85) of the 2x2 patches, 2,048 hidden queries each; every draw keyed on
    (seed, epoch, idx) so batches are exactly reproducible)."""

    def __init__(self, builder: SceneBuilder, cfg, seed: int):
        self.b, self.tc, self.seed, self.epoch = builder, cfg.train, int(seed), 0
        self.train = builder.c.split["train"]

    def __len__(self):
        return max(1, self.train.size // int(self.tc.batch_frames))

    def _split(self, t, rng):
        avail = self.b.c.available(t)
        ratio = float(self.tc.mask_min + (self.tc.mask_max - self.tc.mask_min) * rng.random())
        vis = is_visible(avail, self.b.c.H, self.b.c.W, ratio, int(rng.integers(0, 2 ** 31 - 1)))
        return (avail[vis], avail[~vis]) if vis.any() and (~vis).any() else None

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, int(self.epoch), int(idx)])
        frames = self.train[rng.permutation(self.train.size)[: int(self.tc.batch_frames)]].tolist()
        pools = []
        for t in frames:
            sp = self._split(int(t), rng)
            while sp is None:
                sp = self._split(int(t), rng)
            pools.append((int(t), *sp))
        n_hid = min(int(self.tc.batch_pixels), min(h.size for _, _, h in pools))
        cases = [self.b.build(t, v, h[rng.permutation(h.size)[:n_hid]]) for t, v, h in pools]
        return collate(cases)


def collate(cases: list[dict]) -> dict:
    import torch
    out = {}
    for k in cases[0]:
        out[k] = torch.from_numpy(np.stack([c[k] for c in cases]))
    return out


def validation_bank(city: CityData, tc):
    """The established per-epoch selection bank (anchor-ntl anchor_train.validation_bank):
    val nights x 2 CMViT masks (ratio 0.75, seed val_mask_seed + 1000 m + t), <= 4,096 hidden."""
    bank = []
    for t in city.split["val"].tolist():
        avail = city.available(t)
        if avail.size < 64:
            continue
        for m in range(int(tc.val_masks)):
            vis = is_visible(avail, city.H, city.W, 0.75, int(tc.val_mask_seed) + 1000 * m + t)
            v, h = avail[vis], avail[~vis]
            if v.size < 8 or h.size < 64:
                continue
            if h.size > int(tc.val_pixels):
                h = h[np.random.default_rng([int(tc.val_mask_seed), t, m]).permutation(h.size)[: int(tc.val_pixels)]]
            bank.append((t, v, h))
    return bank
