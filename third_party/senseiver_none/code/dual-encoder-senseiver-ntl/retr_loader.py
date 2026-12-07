"""dual-encoder-senseiver-ntl/retr_loader.py

``RetrievalLoader`` — extends ``DualEncoderLoader`` (so the strict (< t) anchor, the f_p
block, the date gate, the REU-faithful cloud mask and the seeded ``(seed, epoch, idx)``
batch RNG are all inherited unchanged) with the two things the retrieval line needs:

1. **A VALIDATION SPLIT** (``val_split: true``). ``self.train_ind`` is narrowed to the
   <= 2022 frames and ``self.val_ind`` holds the 2023 frames, per ``retr_split``. The 2024
   test set is not touched anywhere. With the split on, no gradient ever sees a 2023 frame,
   so ``val_r2`` is a genuine held-out selection signal (see val_metric.py).

2. **PER-QUERY kNN TOKENS** (``retr_k > 0``). For each query pixel, the ``K`` nearest
   pixels that are OBSERVED in this frame's sensor set — the same ``s_idx`` the encoder
   sees, so retrieval adds no information the model did not already have; it only makes it
   *locally addressable*.

   Only compact per-neighbour arrays travel through the DataLoader; the model gathers the
   128-channel positional encoding on the GPU from its own cached table (``retr_model``).
   Shipping assembled tokens would move ~35 MB/frame instead of ~1.6 MB.

       nbr_idx  (n_q, K) int64    flat pixel index of each neighbour (-> PE gather)
       nbr_val  (n_q, K) float32  normalised field value at the neighbour  (an OBSERVED px)
       nbr_p30  (n_q, K) float32  the run's anchor p_mean30 AT the neighbour (strict, < t)
       nbr_geo  (n_q, K, 3) f32   [dy, dx, dist] / GEO_SCALE, neighbour minus query

   ``nbr_p30`` is read from this loader's own anchor bank, the same one ``build_prior``
   uses, so a token's ``v - p30`` and the decoder's ``p_raw`` can never drift apart.

   Ties/short sensor sets: if a frame has fewer than K sensors the nearest neighbour is
   repeated to fill (attention over duplicate keys simply re-weights it), and the event is
   counted in ``self.n_padded`` — it is reported, never silent.

RETRIEVAL DROPOUT IS OFF BY DESIGN. Invariant 4 ("prior-dropout is extended to every new
prior stream") does not apply here: the retrieval stream carries *observations*, not prior.
E1's sensor stream has never been dropped either, and dropping the retrieval stream would
handicap exactly the pathway under test. ``retr_dropout`` exists in the config and defaults
to 0.0; it is reported with every run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths                                              # noqa: F401,E402
import retr_split                                         # noqa: E402
from de_loader import DualEncoderLoader                   # noqa: E402

GEO_SCALE = 32.0            # px; makes [dy, dx, dist] O(0.1-1) at typical neighbour ranges
TOKEN_CH = {"residual": 3, "raw": 1}    # non-PE, non-geometry channels (see retrieval_decoder)
N_GEO = 3


def token_channels(mode, pos_ch):
    if mode not in TOKEN_CH:
        raise ValueError(f"retr_token must be one of {sorted(TOKEN_CH)}, got {mode!r}")
    return TOKEN_CH[mode] + int(pos_ch) + N_GEO


class RetrievalLoader(DualEncoderLoader):
    def __init__(self, data_config):
        super().__init__(data_config)
        self.retr_k = int(data_config.get("retr_k", 0) or 0)
        self.retr_token = str(data_config.get("retr_token", "residual")).lower()
        if self.retr_token not in TOKEN_CH:
            raise ValueError(f"retr_token must be one of {sorted(TOKEN_CH)}")
        self.n_padded = 0

        # ── validation split ────────────────────────────────────────────────
        self.val_split = bool(data_config.get("val_split", False))
        self.val_ind = torch.zeros(0, dtype=torch.long)
        if self.val_split:
            tr, va = retr_split.split_train_val(self.train_ind.numpy(), self.year)
            self.train_ind = torch.as_tensor(tr, dtype=torch.long)
            self.val_ind = torch.as_tensor(va, dtype=torch.long)
            if self.batch_frames > self.train_ind.numel():
                self.batch_frames = int(self.train_ind.numel())
                data_config["batch_frames"] = self.batch_frames
            self.num_batches = max(1, int(self.train_ind.numel()) // self.batch_frames)
            data_config["num_batches"] = self.num_batches
            print(f"[RetrievalLoader] VAL SPLIT ON — "
                  + retr_split.describe(self.train_ind.numpy(), self.val_ind.numpy(),
                                        self.test_ind.numpy())
                  + f"  ({self.num_batches} batches/epoch)", flush=True)
        else:
            print("[RetrievalLoader] val_split OFF (frozen-protocol behaviour)", flush=True)

        pos_ch = int(self.pos_encodings.shape[1])
        data_config["retr_k"] = self.retr_k
        data_config["retr_token"] = self.retr_token
        data_config["retr_token_ch"] = token_channels(self.retr_token, pos_ch)
        data_config["val_split"] = self.val_split
        print(f"[RetrievalLoader] retr_k={self.retr_k} token={self.retr_token} "
              f"token_ch={data_config['retr_token_ch']} (pos_ch={pos_ch})", flush=True)

    # ── per-query nearest-observed neighbours ───────────────────────────────
    def knn_tokens(self, t, s_idx, q_idx, k=None, tree=None):
        """(nbr_idx, nbr_val, nbr_p30, nbr_geo) for each query's K nearest SENSOR pixels.

        ``tree`` lets a caller reuse an already-built cKDTree over ``rowcol[s_idx]``."""
        k = int(self.retr_k if k is None else k)
        if k <= 0:
            return None
        s_idx = np.asarray(s_idx)
        q_idx = np.asarray(q_idx)
        k_eff = min(k, s_idx.size)
        tree = cKDTree(self.rowcol[s_idx]) if tree is None else tree
        dist, loc = tree.query(self.rowcol[q_idx], k=k_eff)
        if k_eff == 1:                                   # cKDTree squeezes k=1
            dist, loc = dist[:, None], loc[:, None]
        if k_eff < k:                                    # repeat-pad with the nearest
            self.n_padded += int(q_idx.size)
            pad = k - k_eff
            dist = np.concatenate([dist, np.repeat(dist[:, :1], pad, 1)], 1)
            loc = np.concatenate([loc, np.repeat(loc[:, :1], pad, 1)], 1)
        nbr_idx = s_idx[loc].astype(np.int64)            # (n_q, k) flat pixel index
        fv = self.data[int(t)].reshape(-1)
        nbr_val = fv[nbr_idx].astype(np.float32)
        nbr_p30 = self.p_mean[int(t)][nbr_idx].astype(np.float32)
        d_rc = self.rowcol[nbr_idx] - self.rowcol[q_idx][:, None, :]      # (n_q, k, 2)
        nbr_geo = np.concatenate([d_rc, dist[..., None].astype(np.float32)],
                                 axis=-1).astype(np.float32) / GEO_SCALE
        return nbr_idx, nbr_val, nbr_p30, nbr_geo

    # ── batch construction (mirrors DualEncoderLoader.__getitem__ exactly) ──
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
        nbr_i, nbr_v, nbr_p, nbr_g = [], [], [], []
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
            if self.retr_k:
                ni, nv, np30, ng = self.knn_tokens(t, s_idx, q_idx)
                nbr_i.append(torch.from_numpy(ni))
                nbr_v.append(torch.from_numpy(nv))
                nbr_p.append(torch.from_numpy(np30))
                nbr_g.append(torch.from_numpy(ng))

        p = float(np.mean([qp.size / (sp.size + qp.size) for _, sp, qp in pools]))
        out = (torch.stack(sensor_in), torch.stack(coords), torch.stack(field),
               torch.tensor(p, dtype=torch.float32), torch.stack(priors))
        # slot 5 stays the E2 prior image (frozen contract); retrieval rides in 6/7/8.
        out = out + (torch.stack(prior_imgs) if self.dual_encoder
                     else torch.zeros(1, dtype=torch.float32),)
        if self.retr_k:
            out = out + (torch.stack(nbr_i), torch.stack(nbr_v), torch.stack(nbr_p),
                         torch.stack(nbr_g))
        return out


def retr_dataloader(data_config, num_workers=0):
    return DataLoader(RetrievalLoader(data_config), batch_size=None, pin_memory=True,
                      shuffle=True, num_workers=num_workers)
