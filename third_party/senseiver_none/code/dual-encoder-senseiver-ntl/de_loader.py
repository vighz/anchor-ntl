"""dual-encoder-senseiver-ntl/de_loader.py

``DualEncoderLoader`` — extends the validated ``PriorAblationLoader`` (identical field,
prior bank, REU-faithful cloud mask, f_p block, prior contract) with three switches:

1. ``use_date_feature`` (Phase 0.2) — when False the standardised ``p_stale`` column is
   zeroed, gating the date feature out of BOTH the decoder query and the trust gate.

2. ``anchor: {inclusive, strict}`` — which prior bank feeds ``p_mean30`` / ``p_std30`` (and
   therefore ``p_raw`` and the whole derived ``f_p`` block):
     * ``inclusive`` — the shipped bank (window ``<= t``; carries a 1/30 self-leak at the
       scored pixels — see results/phase0/PHASE0_LEAKAGE_AUDIT.md). Kept as the default so
       the CMViT comparison stays apples-to-apples: CMViT's own X-2 channel is the NASA
       Last_30_Clear_Average product, which has the same property.
     * ``strict`` — ``strict_priors.build_strict_stats`` (window ``< t``). Because the
       standardiser and the anomaly scale ``sigma_anom`` were fit against the inclusive
       anchor, BOTH are refit here against the strict anchor into separate caches, so no
       inclusive statistic ever leaks into a strict run.

3. **Seeded batch RNG** — the upstream loaders call ``np.random.default_rng()`` UNSEEDED
   (cond_loader.py:195, loader.py:117), so per-batch cloud masks came from fresh OS entropy
   and two same-seed runs diverged (measured run-to-run spread: 0.0011 R2 / 0.259 Bias,
   which swamped the date-ON/OFF effect). Here every stochastic draw in ``__getitem__`` —
   frame choice, cloud split, sensor/query subsampling — comes from
   ``default_rng([seed, epoch, idx])``. Two runs at the same seed therefore see the
   *identical* training-mask sequence, making same-seed A/B arms exactly paired.
   ``epoch`` is pushed in by ``EpochSeeder`` (train.py) each epoch; workers are re-forked
   per epoch so they inherit it.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402
from torch.utils.data import DataLoader                   # noqa: E402

import paths                                              # noqa: F401,E402
from loader import PriorAblationLoader                    # noqa: E402  decoder_prior_ablations/
from date_gate import DATE_COL                            # noqa: E402  models/
import strict_priors                                      # noqa: E402
import prior_features as pf                               # noqa: E402  decoder_prior_ablations/models/
from prior_encoder import grid_cells, pool_prior          # noqa: E402  models/

# E2 image channels -> the name of their train-frame standardiser column in
# prior_feat_std*.json. NTL is a single DNB band: these are prior STATISTICS, not colours.
E2_CHANNELS = {"mean": "p30", "p_std": "p_std30", "gradmag": "gradmag",
               "mean3x3": "mean3x3", "std3x3": "std3x3"}

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


class DualEncoderLoader(PriorAblationLoader):
    def __init__(self, data_config):
        super().__init__(data_config)                      # inclusive bank + its standardisers
        self.use_date_feature = bool(data_config.get("use_date_feature", True))
        self.anchor = str(data_config.get("anchor", "inclusive")).lower()
        if self.anchor not in ("inclusive", "strict"):
            raise ValueError(f"anchor must be inclusive|strict, got {self.anchor!r}")
        self.batch_seed = int(data_config.get("seed", 0) or 0)
        self.epoch = 0
        # ── E2 prior-image stream (Phase 1) ──────────────────────────────────
        self.dual_encoder = bool(data_config.get("dual_encoder", False))
        self.prior_stride = int(data_config.get("prior_stride", 1) or 1)
        # Phase 3 (Stage C): which prior statistics E2 sees as image channels.
        # "mean" is p_mean30; the NTL band is single-channel DNB radiance, so these are extra
        # prior STATISTICS, not colour channels.
        self.e2_channels = list(data_config.get("e2_channels", ["mean"]))
        self.e2_standardize = bool(data_config.get("e2_standardize", False))
        if self.dual_encoder:
            self._cell_idx, self._cell_shape = grid_cells(self.H, self.W, self.prior_stride)
            data_config["prior_stride"] = self.prior_stride
            data_config["e2_channels"] = self.e2_channels
            data_config["e2_prior_ch"] = len(self.e2_channels)
            data_config["e2_standardize"] = self.e2_standardize
            bad = [c for c in self.e2_channels if c not in E2_CHANNELS]
            if bad:
                raise ValueError(f"unknown e2_channels {bad}; have {sorted(E2_CHANNELS)}")

        if self.anchor == "strict":
            self._install_strict_anchor(data_config)

        data_config["use_date_feature"] = self.use_date_feature
        data_config["anchor"] = self.anchor
        print(f"[DualEncoderLoader] anchor={self.anchor} "
              f"use_date_feature={self.use_date_feature} batch_seed={self.batch_seed} "
              f"sigma_anom={self.sigma_anom:.6f} dual_encoder={self.dual_encoder}"
              + (f" prior_tokens={self._cell_idx.size} (stride {self.prior_stride})"
                 f" e2_channels={self.e2_channels} std={self.e2_standardize}"
                 if self.dual_encoder else ""), flush=True)

    # ── E2 prior image ───────────────────────────────────────────────────────
    def _e2_raster(self, t, name):
        """(H, W) raster for one E2 channel, in the loader's anchor regime."""
        t = int(t)
        if name == "mean":
            return self.p_mean[t].reshape(self.H, self.W)
        if name == "p_std":
            return self.p_std[t].reshape(self.H, self.W)
        return self._fp_rasters(t)[E2_CHANNELS[name]]      # gradmag / mean3x3 / std3x3

    def prior_image(self, t):
        """(n_cells, n_ch) float32 prior image for frame t, in the loader's anchor regime.

        Only the VALUES travel through the DataLoader; the model concatenates the cached PE
        of the same cell centres. The prior has 100% coverage by construction (see
        strict_priors' fallback ladder), so no NaN/no-data handling is needed here.

        ``e2_standardize`` z-scores each channel with **train-frame-only** statistics
        (data/prior_feat_std_strict.json). It is OFF for the Phase-1 single-channel arm
        (which fed raw p30), so that reference stays bit-exact; the Phase-3 ladder turns it
        ON for every arm -- including a 1-channel control -- because the raw channels differ
        in scale by ~7x (p30 sd 0.127 vs p_std30 sd 0.019) and an unstandardised stack would
        confound "more channels" with "wildly different channel scales".
        """
        cols = []
        for name in self.e2_channels:
            r = pool_prior(self._e2_raster(t, name), self.prior_stride).astype(np.float32)
            if self.e2_standardize:
                i = self._fp_index(name)
                r = (r - self.fp_mean[i]) / self.fp_std[i]
            cols.append(r)
        return np.stack(cols, axis=1).astype(np.float32)

    def _fp_index(self, name):
        """Column of ``prior_feat_std*.json`` holding this channel's train-frame stats."""
        return pf.FP_NAMES.index(E2_CHANNELS[name])

    # ── strict anchor ────────────────────────────────────────────────────────
    def _install_strict_anchor(self, data_config):
        pm, ps, tier = strict_priors.build_strict_stats(verbose=False)
        T = pm.shape[0]
        self.p_mean = pm.reshape(T, -1)
        self.p_std = ps.reshape(T, -1)
        self.fallback_tier = tier.reshape(T, -1)
        # refit BOTH standardisers against the strict anchor (separate caches)
        self.stat_mean, self.stat_std, self.sigma_anom = self._fit_stats_strict()
        data_config["sigma_anom"] = float(self.sigma_anom)
        (self.fp_mean, self.fp_std,
         self.p30_mean, self.p30_std) = self._fit_fp_strict()

    def _fit_stats_strict(self, n_frames=12, per_frame=3):
        """Mirror of CondColumbusLoader._fit_standardizer against the strict anchor.
        Deterministic (rng seed 0), cached to data/cond_standardizer_strict.json."""
        cache = DATA / "cond_standardizer_strict.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            return (np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32),
                    float(d["sigma_anom"]))
        rng = np.random.default_rng(0)
        train_idx = self.train_ind.numpy()
        pick = rng.choice(train_idx, size=min(n_frames, train_idx.size), replace=False)
        cols, anoms = [], []
        for t in pick:
            for _ in range(per_frame):
                sp = self._cloud_split(int(t), rng)
                if sp is None:
                    continue
                s_idx, q_idx = sp
                cols.append(self._raw_stats(int(t), s_idx, q_idx))
                anoms.append(self.data[int(t)].reshape(-1)[q_idx] - self.p_mean[int(t)][q_idx])
        allc = np.concatenate(cols, 0)
        mean = allc.mean(0).astype(np.float32)
        std = (allc.std(0) + 1e-6).astype(np.float32)
        sigma = float(np.concatenate(anoms).std() + 1e-6)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(mean=mean.tolist(), std=std.tolist(),
                                         sigma_anom=sigma, anchor="strict"), indent=2))
        print(f"[DualEncoderLoader] strict standardiser: sigma_anom={sigma:.6f}", flush=True)
        return mean, std, sigma

    def _fit_fp_strict(self, n_frames=12, per_frame_pix=4096):
        """Mirror of PriorAblationLoader._fit_fp_standardizer against the strict rasters."""
        cache = DATA / "prior_feat_std_strict.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            m, s = np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32)
            return m, s, float(m[0]), float(s[0])
        rng = np.random.default_rng(0)
        train_idx = self.train_ind.numpy()
        pick = rng.choice(train_idx, size=min(n_frames, train_idx.size), replace=False)
        cols = []
        for t in pick:
            avail = np.where(self.mask[int(t)].reshape(-1))[0]
            if avail.size == 0:
                continue
            sub = avail[rng.permutation(avail.size)[:per_frame_pix]]
            cols.append(self._raw_fp(int(t), sub))
        allc = np.concatenate(cols, 0)
        mean = allc.mean(0).astype(np.float32)
        std = (allc.std(0) + 1e-6).astype(np.float32)
        cache.write_text(json.dumps(dict(mean=mean.tolist(), std=std.tolist(),
                                         names=list(pf.FP_NAMES), anchor="strict"), indent=2))
        return mean, std, float(mean[0]), float(std[0])

    # ── date gate ────────────────────────────────────────────────────────────
    def build_prior(self, t, s_idx, q_idx):
        prior = super().build_prior(t, s_idx, q_idx)
        if not self.use_date_feature:
            prior = prior.copy()
            prior[:, DATE_COL] = 0.0                       # standardised p_stale -> train mean
        return prior

    # ── seeded batch construction ────────────────────────────────────────────
    def __getitem__(self, idx):
        rng = np.random.default_rng([self.batch_seed, int(self.epoch), int(idx)])

        sel = rng.permutation(self.train_ind.numel())[:self.batch_frames]
        frames = self.train_ind[torch.as_tensor(sel, dtype=torch.long)].tolist()

        pools = []
        for t in frames:
            sp = self._cloud_split(int(t), rng)
            while sp is None:
                sp = self._cloud_split(int(t), rng)
            pools.append((int(t), sp[0], sp[1]))

        n_sens = min(sp.size for _, sp, _ in pools)
        if self.max_sensors:
            n_sens = min(n_sens, self.max_sensors)
        n_q = min(self.batch_pixels, min(qp.size for _, _, qp in pools))

        sensor_in, coords, field, priors, prior_imgs = [], [], [], [], []
        for t, sp, qp in pools:
            s_idx = sp[rng.permutation(sp.size)[:n_sens]]
            q_idx = qp[rng.permutation(qp.size)[:n_q]]
            fv = torch.from_numpy(self.data[t].reshape(-1))
            q_t = torch.as_tensor(q_idx, dtype=torch.long)
            sensor_in.append(self.sensor_features(t, s_idx))
            coords.append(self.pos_encodings[q_t])
            field.append(fv[q_t][:, None])
            priors.append(torch.from_numpy(self.build_prior(t, s_idx, q_idx)))
            if self.dual_encoder:
                prior_imgs.append(torch.from_numpy(self.prior_image(t)))

        p = float(np.mean([qp.size / (sp.size + qp.size) for _, sp, qp in pools]))
        out = (torch.stack(sensor_in), torch.stack(coords), torch.stack(field),
               torch.tensor(p, dtype=torch.float32), torch.stack(priors))
        if self.dual_encoder:
            out = out + (torch.stack(prior_imgs),)
        return out


def de_dataloader(data_config, num_workers=0):
    return DataLoader(DualEncoderLoader(data_config), batch_size=None,
                      pin_memory=True, shuffle=True, num_workers=num_workers)
