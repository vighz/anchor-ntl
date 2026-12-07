"""columbus_ntl/columbus_loader.py

Masked, random-split dataloader for the Columbus NTL field (see ``columbus_data.py``).

Every frame is partially masked and the mask varies day to day, so the base
``senseiver_loader`` assumptions (one global ``pix_avail`` from frame 0, fixed sensor
locations for all frames) do not hold.  ``MaskedColumbusLoader`` therefore overrides
``__init__`` / ``__getitem__`` and, **per batch**:

  1. picks one fraction ``p ~ U(sensor_frac_min, sensor_frac_max)``;
  2. for each frame, shuffles that frame's *available* (non-NaN) pixels and splits them
     into a ``p`` sensor-pool and a disjoint ``1-p`` query-pool (fresh per frame, so
     sensor locations are never fixed across frames);
  3. subsamples up to ``num_sensors`` / ``batch_pixels`` from each pool, clamped to the
     batch-minimum pool size so tensors stay regular (multi-frame batches work).

The query pixels are held out from the sensors and carry the loss, i.e. a genuine
reconstruction / "validation" objective (unlike the base loader where queries may
overlap sensors).

Phase 1 emits the base 3-tuple ``(sensor_in, coords, field_values)``, matching
``SenseiverKNN.training_step``'s ``prior_mode='none'`` branch, so the model is unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# make the upstream Senseiver helpers importable (repo rule: senseiver/ stays unmodified)
_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "senseiver", str(Path(__file__).resolve().parent)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from positional import PositionalEncoder          # noqa: E402  senseiver/positional.py
from dataloaders import senseiver_loader           # noqa: E402  base type (bypassed init)

import columbus_data                               # noqa: E402
from scattered_knn_prior import (ScatteredKNNPrior, grid_coords_for,  # noqa: E402
                                 build_fit_samples, N_PRIOR_FEATURES, assemble_prior,
                                 NPRIOR_BY_BASELINE, KNN_BASELINES, canon_baseline)


def masked_columbus_dataloader(data_config, num_workers=0):
    return DataLoader(MaskedColumbusLoader(data_config), batch_size=None,
                      pin_memory=True, shuffle=True, num_workers=num_workers)


# number of timestamp-derived covariate channels: [sin/cos day-of-year, sin/cos day-of-week]
N_COV = 4


def frame_covariates(dates):
    """Cheap, always-available covariates from the per-frame date strings (n_frames,).

    Daily VIIRS composites carry no hour-of-day, so we encode the two cyclic signals that
    exist: the seasonal cycle (day-of-year) and the human-activity cycle (day-of-week),
    each as a (sin, cos) pair. Unparseable dates ('unknown') get a zero (neutral) vector.
    Returns (n_frames, N_COV) float32. These are frame-level (never per-query) and are
    leakage-safe — derived only from the timestamp, never the field values.
    """
    from datetime import date as _date
    out = np.zeros((len(dates), N_COV), np.float32)
    for i, s in enumerate(dates):
        try:
            y, m, d = (int(x) for x in str(s).split("-"))
            dt = _date(y, m, d)
        except Exception:
            continue                                          # leave zeros for 'unknown'
        doy = dt.timetuple().tm_yday                          # 1..366
        dow = dt.weekday()                                    # 0=Mon..6=Sun
        out[i] = [np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                  np.sin(2 * np.pi * dow / 7.0), np.cos(2 * np.pi * dow / 7.0)]
    return out


class MaskedColumbusLoader(senseiver_loader):
    """Per-frame masked loader with a random sensor/query split every batch.

    Subclasses ``senseiver_loader`` for type compatibility but intentionally does NOT
    call ``super().__init__`` — the base builds a fixed global sensor set / ``pix_avail``
    that do not apply to per-frame-masked data.
    """

    def __init__(self, data_config):
        f = columbus_data.load_field()
        self.data = f["data"]                       # (T,H,W) f32 in [0,1], masked->0
        self.mask = f["mask"]                       # (T,H,W) bool, True = available
        self.year = f["year"]
        self.norm_meta = f["meta"]
        T, H, W = self.data.shape
        self.H, self.W = int(H), int(W)

        # config the model needs (mutate data_config in place, like the base loader)
        data_config["image_size"] = [H, W]
        data_config["im_ch"] = 1
        data_config["total_frames"] = int(T)

        self.data_name = data_config.get("data_name", "columbus")
        self.batch_frames = int(data_config["batch_frames"])
        self.batch_pixels = int(data_config["batch_pixels"])
        # sensors are UNCAPPED by default (use the full p-fraction sensor pool); an
        # optional --max_sensors cap can bound them to match a lighter regime.
        _mc = data_config.get("max_sensors")
        self.max_sensors = int(_mc) if _mc else None
        self.frac_min = float(data_config.get("sensor_frac_min", 0.2))
        self.frac_max = float(data_config.get("sensor_frac_max", 0.8))
        self.min_avail = int(data_config.get("min_avail", 2048))

        # train/test split: 'year' (2012-2024 vs 2025) or 'paper_index' (first 1952
        # chronological frames vs the rest) for the reference-paper comparison.
        self.split_mode = str(data_config.get("split_mode", "year"))

        # training-time artificial masking: 'random' scatters each frame's available
        # pixels into sensor/query pools (our method as-is); 'cloud' holds out a
        # cloud-shaped fraction of the VISIBLE pixels as queries, mirroring the Orry/CMViT
        # cloud-inpainting protocol (and our eval mask). train_mask_min/max bound that
        # held-out visible fraction (~0.5-0.85 brackets the 55/65/75% eval sweep).
        self.train_mask_style = str(data_config.get("train_mask_style", "random"))
        self.mask_min = float(data_config.get("train_mask_min", 0.5))
        self.mask_max = float(data_config.get("train_mask_max", 0.85))

        # per-frame available pixel counts (read the mask once)
        self.avail_count = self.mask.reshape(T, -1).sum(axis=1)      # (T,) int

        train_idx_raw, test_idx = columbus_data.split_indices(self.year, self.split_mode)
        # only keep frames with enough available pixels to form both pools reliably
        train_idx = train_idx_raw[self.avail_count[train_idx_raw] >= self.min_avail]
        tf = data_config.get("training_frames")
        if tf and tf < train_idx.size:              # optional cap (random subset)
            # SEED the subset (local generator) so a shared --seed makes every model
            # train on the IDENTICAL frames -> strictly fair prior comparison. Unseeded
            # (seed=None) keeps the old random-per-run behaviour.
            _seed = data_config.get("seed")
            g = torch.Generator()
            if _seed is not None:
                g.manual_seed(int(_seed))
            sel = torch.randperm(train_idx.size, generator=g)[:int(tf)].numpy()
            train_idx = np.sort(train_idx[sel])
        self.train_ind = torch.as_tensor(train_idx, dtype=torch.long)
        self.test_ind = torch.as_tensor(test_idx, dtype=torch.long)

        if self.batch_frames > self.train_ind.numel():
            self.batch_frames = int(self.train_ind.numel())
            data_config["batch_frames"] = self.batch_frames

        # sine-cosine positional encodings for the full grid (reuse upstream)
        self.pos_encodings = PositionalEncoder((H, W, 1), data_config["space_bands"]).float()

        # epoch length ~ one pass over the training frames
        self.num_batches = max(1, int(self.train_ind.numel()) // self.batch_frames)
        data_config["num_batches"] = self.num_batches

        # ── kNN prior (feature / gate / retrieval / condition / retrieval_tied) ────
        # 'none' = plain Senseiver.
        self.prior_mode = str(data_config.get("prior_mode", "none"))
        self.use_prior = self.prior_mode in ("feature", "gate", "retrieval",
                                             "condition", "retrieval_tied")
        self.use_tokens = self.prior_mode == "retrieval"            # old [val,Δcoord,dist]
        self.use_tied_tokens = self.prior_mode == "retrieval_tied"  # [value_delta, PE]
        # gate/retrieval additive baseline + feature layout (see scattered_knn_prior):
        # idw | temporal | temporal_plus | temporal_feat | temporal_only.
        self.prior_baseline = canon_baseline(data_config.get("prior_baseline", "idw"))
        # temporal baseline binning: 'annual' (single climatology) or 'monthly'
        # (per-calendar-month climatology, routed per frame by date).
        self.temporal_agg = str(data_config.get("temporal_agg", "annual"))
        self.needs_knn = self.prior_baseline in KNN_BASELINES
        self.needs_cs = self.prior_baseline != "idw"
        self.cs_mean, self.cs_std = 0.0, 1.0
        pos_ch = int(self.pos_encodings.shape[-1])
        if self.use_prior:
            self.grid_coords = grid_coords_for([H, W])          # (H*W, ndim)
            data_config["n_prior"] = NPRIOR_BY_BASELINE[self.prior_baseline]
            # retrieval_tied tokens are [value_delta(1), PE(pos_ch)] so they can share the
            # sensor encoder projection; old retrieval tokens are [val, Δcoord, dist].
            data_config["token_channels"] = (1 + pos_ch if self.use_tied_tokens
                                             else 1 + len([H, W]) + 1)
            if self.needs_knn:
                self.prior = ScatteredKNNPrior(
                    k=int(data_config.get("prior_k", 64)),
                    power=float(data_config.get("prior_power", 2.0)),
                    log1p=bool(data_config.get("prior_log1p", False)),
                    aniso=data_config.get("prior_aniso"))
                # fit the feature standardiser DETERMINISTICALLY on raw train frames so
                # eval (which refits identically) sees the same feature scaling.
                samples = build_fit_samples(self.data, self.mask, train_idx_raw,
                                            self.grid_coords, seed=0)
                self.prior.fit_standardizer(samples, with_tokens=self.use_tokens)
            if self.needs_cs:
                cs = np.asarray(columbus_data.temporal_baseline(
                    granularity=self.temporal_agg, split_mode=self.split_mode), np.float32)
                if cs.ndim == 2:                                  # annual -> 1-row stack
                    cs = cs[None]
                self.temporal = cs.reshape(cs.shape[0], -1)       # (n_bins, H*W)
                self.frame_bin = columbus_data.frame_bins(self.temporal_agg)  # (T,)
                # standardiser for the temporal FEATURE (temporal_plus/feat) over the
                # whole stack so scaling is stable across month bins.
                self.cs_mean = float(cs.mean())
                self.cs_std = float(cs.std()) or 1.0
        else:
            data_config["n_prior"] = 0

        # ── timestamp covariates for FiLM conditioning (condition mode, Task 3) ────
        self.use_covariates = bool(data_config.get("use_covariates", False))
        n_cov = N_COV if self.use_covariates else 0
        data_config["n_cov"] = n_cov
        if self.use_covariates:
            self.frame_cov = frame_covariates(columbus_data.frame_dates())  # (T, N_COV)

        # debug hooks for the unit test (populated by the last __getitem__ call)
        self._dbg_sensor_idx = None
        self._dbg_query_idx = None
        self._dbg_p = None

        _mask_desc = (f"cloud-shaped, hold out U({self.mask_min},{self.mask_max}) of visible"
                      if self.train_mask_style == "cloud"
                      else f"random sensor_frac U({self.frac_min},{self.frac_max})")
        print(f"[MaskedColumbusLoader] split={self.split_mode}  train {self.train_ind.numel()} "
              f"frames (>= {self.min_avail} avail) / test {self.test_ind.numel()}, grid {H}x{W}, "
              f"{self.num_batches} batches/epoch, train_mask={self.train_mask_style} "
              f"[{_mask_desc}], sensors="
              f"{'uncapped' if self.max_sensors is None else self.max_sensors}, "
              f"batch_pixels={self.batch_pixels}")

    def __len__(self):
        return self.num_batches

    def _avail_idx(self, t):
        """Flat indices of available pixels in frame t (row-major)."""
        return np.where(self.mask[t].reshape(-1))[0]

    def _random_split_pools(self, frames):
        """Random-scatter sensor/query split (our method as-is). Returns
        (sensor_pools, query_pools, p) with p ~ U(frac_min, frac_max) the batch sensor
        fraction (torch RNG => per-worker safe)."""
        p = float(self.frac_min + (self.frac_max - self.frac_min) * torch.rand(()).item())
        sensor_pools, query_pools = [], []
        for t in frames:
            avail = self._avail_idx(t)
            perm = avail[torch.randperm(avail.size).numpy()]
            cut = min(max(int(round(p * avail.size)), 1), avail.size - 1)  # both pools non-empty
            sensor_pools.append(perm[:cut])
            query_pools.append(perm[cut:])
        return sensor_pools, query_pools, p

    def _cloud_split_pools(self, frames):
        """Cloud-shaped sensor/query split (mirror the Orry/CMViT protocol): hold out a
        cloud-shaped fraction q ~ U(mask_min, mask_max) of each frame's VISIBLE pixels as
        queries; the rest are sensors. Returns (sensor_pools, query_pools, p=1-q), or None
        if any selected frame has no fully-clear 2x2 patch (rare -> caller uses random)."""
        q = float(self.mask_min + (self.mask_max - self.mask_min) * torch.rand(()).item())
        rng = np.random.default_rng()                   # fresh entropy -> independent per worker
        sensor_pools, query_pools = [], []
        for t in frames:
            avail = self._avail_idx(t)
            is_sensor = columbus_data.orry_patch_mask(avail, self.H, self.W, q, rng,
                                                      ratio_of="visible")
            sp, qp = avail[is_sensor], avail[~is_sensor]
            if sp.size < 1 or qp.size < 1:
                return None                             # degenerate frame -> random fallback
            sensor_pools.append(sp)
            query_pools.append(qp)
        return sensor_pools, query_pools, (1.0 - q)

    def __getitem__(self, idx):
        # frames for this batch
        sel = torch.randperm(self.train_ind.numel())[:self.batch_frames]
        frames = self.train_ind[sel].tolist()

        # per-frame disjoint sensor/query pools (cloud-shaped or random-scatter). ``p`` is
        # the batch sensor fraction, carried through for live logging in the model.
        pools = self._cloud_split_pools(frames) if self.train_mask_style == "cloud" else None
        if pools is None:                               # 'random', or a degenerate cloud batch
            pools = self._random_split_pools(frames)
        sensor_pools, query_pools, p = pools

        # sensors uncapped (full p-pool), only clamped to the batch-min pool so tensors
        # stay regular; an optional max_sensors bounds them. queries subsampled to
        # batch_pixels for the loss. both clamped to batch-min -> regular shapes.
        n_sens = min(sp.size for sp in sensor_pools)
        if self.max_sensors:
            n_sens = min(n_sens, self.max_sensors)
        n_q = min(self.batch_pixels, min(qp.size for qp in query_pools))

        sensor_in, coords, field, priors, tokens = [], [], [], [], []
        dbg_s, dbg_q = [], []
        for t, sp, qp in zip(frames, sensor_pools, query_pools):
            s_idx = sp[torch.randperm(sp.size)[:n_sens].numpy()]
            q_idx = qp[torch.randperm(qp.size)[:n_q].numpy()]
            fv_np = self.data[t].reshape(-1)                          # (H*W,) numpy
            fv = torch.from_numpy(fv_np)
            s_t = torch.as_tensor(s_idx, dtype=torch.long)
            q_t = torch.as_tensor(q_idx, dtype=torch.long)
            s_val = fv[s_t][:, None]                                  # (n_sens,1)
            sensor_in.append(torch.cat([s_val, self.pos_encodings[s_t]], dim=-1))
            coords.append(self.pos_encodings[q_t])
            field.append(fv[q_t][:, None])                           # (n_q,1)
            if self.use_prior:
                # per-frame scattered kNN prior (only when the baseline needs IDW
                # stats); numpy, runs in the dataloader worker, overlaps the GPU step.
                f6 = tok = None
                if self.needs_knn and self.use_tied_tokens:
                    # tied retrieval: neighbour token = [value_delta, PE(neighbour_pos)]
                    # so it shares the sensor encoder projection (see RetrievalTiedDecoder).
                    f6, nbr_idx, vdelta = self.prior.features_and_tied_tokens(
                        self.grid_coords[q_idx], self.grid_coords[s_idx], fv_np[s_idx])
                    nbr_flat = torch.as_tensor(s_idx[nbr_idx], dtype=torch.long)  # (n_q,k)
                    pe = self.pos_encodings[nbr_flat]                            # (n_q,k,pos_ch)
                    tok = torch.cat([torch.from_numpy(vdelta)[..., None], pe], dim=-1)
                elif self.needs_knn:
                    f6, tok = self.prior.features_and_tokens(
                        self.grid_coords[q_idx], self.grid_coords[s_idx], fv_np[s_idx],
                        with_tokens=self.use_tokens)
                cs_q = (self.temporal[self.frame_bin[t]][q_idx]  # month-matched baseline
                        if self.needs_cs else None)
                prior_np = assemble_prior(f6, cs_q, self.prior_baseline,
                                          self.cs_mean, self.cs_std)
                priors.append(torch.from_numpy(prior_np))            # (n_q, n_prior+1)
                if self.use_tokens:
                    tokens.append(torch.from_numpy(tok))             # (n_q, k, 4)
                elif self.use_tied_tokens:
                    tokens.append(tok)                               # (n_q, k, 1+pos_ch)
            dbg_s.append(s_idx)
            dbg_q.append(q_idx)

        self._dbg_sensor_idx, self._dbg_query_idx, self._dbg_p = dbg_s, dbg_q, p
        # batch order: (sensor_in, coords, field, p [, prior [, tokens]] [, cov]). p is
        # carried so the model can log the random sensor fraction live; cov (if present)
        # is always LAST and the model dispatches by prior_mode (see SenseiverColumbus).
        out = [torch.stack(sensor_in), torch.stack(coords), torch.stack(field),
               torch.tensor(p, dtype=torch.float32)]
        if self.use_prior:
            out.append(torch.stack(priors))
            if self.use_tokens or self.use_tied_tokens:
                out.append(torch.stack(tokens))
        if self.use_covariates:
            # frame-level covariate broadcast to every query pixel -> (B, n_q, N_COV)
            cov = torch.from_numpy(self.frame_cov[np.asarray(frames)])
            out.append(cov[:, None, :].expand(-1, n_q, -1).contiguous())
        return tuple(out)


# ── unit test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = dict(data_name="columbus", num_sensors=8, batch_frames=8, batch_pixels=2048,
               space_bands=32, training_frames=200, sensor_frac_min=0.2,
               sensor_frac_max=0.8, min_avail=2048)  # no max_sensors -> uncapped
    ds = MaskedColumbusLoader(cfg)
    print("image_size:", cfg["image_size"], "num_batches:", cfg["num_batches"])

    si, co, fv, p = ds[0]
    print("shapes  sensor_in", tuple(si.shape), " coords", tuple(co.shape),
          " field", tuple(fv.shape), f"  p={float(p):.3f}  (n_sens={si.shape[1]})")

    # regular tensors
    assert si.dim() == co.dim() == fv.dim() == 3
    assert si.shape[0] == co.shape[0] == fv.shape[0] == cfg["batch_frames"]
    assert co.shape[1] <= cfg["batch_pixels"] and co.shape[1] == fv.shape[1]
    # uncapped: sensor count reflects the p-fraction of available (thousands), not a cap
    assert si.shape[1] > cfg["num_sensors"]
    # p returned == drawn p, in the requested band
    assert abs(float(p) - ds._dbg_p) < 1e-6
    assert cfg["sensor_frac_min"] <= ds._dbg_p <= cfg["sensor_frac_max"]
    # sensor / query index sets disjoint per frame; no NaNs
    for s_idx, q_idx in zip(ds._dbg_sensor_idx, ds._dbg_query_idx):
        assert np.intersect1d(s_idx, q_idx).size == 0, "sensor/query overlap!"
    assert not torch.isnan(si).any() and not torch.isnan(fv).any()
    assert float(si[..., 0].min()) >= 0.0 and float(fv.max()) <= 1.0000001

    # locations are not fixed: re-draw the batch and confirm the split changed
    prev = [set(map(int, a)) for a in ds._dbg_sensor_idx]
    _ = ds[0]
    now = [set(map(int, a)) for a in ds._dbg_sensor_idx]
    assert any(prev[0] != s for s in now), "sensor locations appear fixed across draws"
    print("disjoint per-frame OK; splits vary across draws OK")
    print("ALL LOADER ASSERTS PASSED")
