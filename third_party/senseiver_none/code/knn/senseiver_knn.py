"""
knn/senseiver_knn.py

Glue that adds the kNN prior to the ORIGINAL Senseiver, with the original gridded
data pipeline untouched:

  * ``senseiver_knn_loader`` subclasses the original ``senseiver_loader`` and, per
    batch, appends the per-frame kNN-prior block (and retrieval tokens) to the
    tuple the original loader already builds.
  * ``SenseiverKNN`` subclasses the original ``Senseiver`` LightningModule, swaps
    ``decoder_1`` for a KNN / Gated / Retrieval decoder, and threads the prior
    (and tokens) through ``forward`` / ``training_step``.

Set ``--prior_mode {feature,gate,retrieval}`` (gate recommended). With
``prior_mode='none'`` you get the original model back, unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_SENSEIVER_DIR = Path(__file__).resolve().parent.parent / "senseiver"
if str(_SENSEIVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SENSEIVER_DIR))

from network_light import Senseiver as _BaseSenseiver       # noqa: E402
from dataloaders import senseiver_loader                    # noqa: E402

from knn_prior import GridKNNPrior, N_PRIOR_FEATURES        # noqa: E402
from knn_decoders import (KNNDecoder, GatedKNNDecoder, RetrievalDecoder,  # noqa: E402
                          ConditionedKNNDecoder, RetrievalTiedDecoder)


# ── data ─────────────────────────────────────────────────────────────────────

def senseiver_knn_dataloader(data_config, num_workers=0):
    return DataLoader(senseiver_knn_loader(data_config), batch_size=None,
                      pin_memory=True, shuffle=True, num_workers=num_workers)


class senseiver_knn_loader(senseiver_loader):
    """Original gridded loader + per-frame kNN prior appended to each batch."""

    def __init__(self, data_config):
        super().__init__(data_config)                       # builds grid, sensors, PE
        self.prior_mode = data_config.get("prior_mode", "gate")
        self.use_prior = self.prior_mode in ("feature", "gate", "retrieval", "condition")
        self.use_tokens = self.prior_mode == "retrieval"
        data_config["n_prior"] = N_PRIOR_FEATURES if self.use_prior else 0

        if self.use_prior:
            self.prior = GridKNNPrior(
                image_size=data_config["image_size"],
                sensor_flat_idx=self.sensors,
                k=int(data_config.get("prior_k", 64)),
                aniso=data_config.get("prior_aniso"),       # list[float] | None
                power=float(data_config.get("prior_power", 2.0)),
                log1p=bool(data_config.get("prior_log1p", False)),
                # only pix_avail is ever queried -> restrict precompute (exact),
                # essential for large 3D grids (plume/pore). Skip the heavy Δcoord
                # array unless retrieval tokens are needed.
                avail_idx=self.pix_avail.numpy(),
                with_tokens=self.use_tokens,
            )
            # fit the feature standardiser on a small sample (first few frames)
            nf = min(8, self.training_frames)
            sample_frames = self.train_ind[:nf]
            sample_pix = self.pix_avail[torch.randperm(*self.pix_avail.shape)[:4096]].numpy()
            sv = self.indexed_sensors[sample_frames].numpy()
            self.prior.fit_standardizer(sample_pix, sv, with_tokens=self.use_tokens)
            data_config["token_channels"] = 1 + len(data_config["image_size"]) + 1

    def __getitem__(self, idx):
        frames = self.train_ind[torch.randperm(self.training_frames)][:self.batch_frames]
        pixels = self.pix_avail[torch.randperm(*self.pix_avail.shape)][:self.batch_pixels]

        sensor_values = self.indexed_sensors[frames]                 # (B, n_s, im_ch)
        sensor_in = torch.cat([sensor_values, self.sensor_positions], axis=-1)
        coords = self.pos_encodings[pixels][None].repeat_interleave(self.batch_frames, axis=0)
        field_values = self.data.flatten(start_dim=1, end_dim=-2)[frames][:, pixels]

        if not self.use_prior:
            return sensor_in, coords, field_values

        pix_np = pixels.numpy()
        sv_np = sensor_values.numpy()
        prior = torch.from_numpy(self.prior.features(pix_np, sv_np))  # (B, n_pix, 6)
        if self.use_tokens:
            tokens = torch.from_numpy(self.prior.tokens(pix_np, sv_np))
            return sensor_in, coords, prior, tokens, field_values
        return sensor_in, coords, prior, field_values


# ── model ────────────────────────────────────────────────────────────────────

class SenseiverKNN(_BaseSenseiver):
    """Original Senseiver + kNN-prior decoder (feature / gate / retrieval)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prior_mode = str(getattr(self.hparams, "prior_mode", "none"))
        n_prior = int(getattr(self.hparams, "n_prior", 0) or 0)
        n_cov = int(getattr(self.hparams, "n_cov", 0) or 0)
        # build the prior decoder whenever a prior mode is set; n_prior may legitimately
        # be 0 (baseline-only variant, e.g. temporal_only) - the decoders handle it.
        if self.prior_mode != "none":
            pos_ch = self.hparams.space_bands * len(self.hparams.image_size) * 2
            common = dict(
                ff_channels=pos_ch, n_prior=n_prior,
                preproc_ch=self.hparams.dec_preproc_ch,
                num_latent_channels=self.hparams.dec_num_latent_channels,
                latent_size=self.hparams.latent_size,
                num_output_channels=self.hparams.im_ch,
                num_cross_attention_heads=self.hparams.dec_num_cross_attention_heads,
                dropout=self.hparams.dropout)
            if self.prior_mode == "retrieval":
                self.decoder_1 = RetrievalDecoder(
                    token_channels=int(getattr(self.hparams, "token_channels", 4)),
                    n_retrieval_latents=int(getattr(self.hparams, "n_retrieval_latents", 4)),
                    retr_heads=int(getattr(self.hparams, "retr_heads", 2)), **common)
            elif self.prior_mode == "retrieval_tied":
                # neighbour-token projection is TIED to the real sensor encoder (see
                # RetrievalTiedDecoder); needs enc_preproc_ch>0 so encoder.preproc exists.
                self.decoder_1 = RetrievalTiedDecoder(
                    sensor_proj=self.encoder.preproc,
                    n_retrieval_latents=int(getattr(self.hparams, "n_retrieval_latents", 4)),
                    retr_heads=int(getattr(self.hparams, "retr_heads", 2)), **common)
            elif self.prior_mode == "condition":
                self.decoder_1 = ConditionedKNNDecoder(n_cov=n_cov, **common)
            elif self.prior_mode == "gate":
                self.decoder_1 = GatedKNNDecoder(**common)
            else:
                self.decoder_1 = KNNDecoder(**common)
            print(f"[SenseiverKNN] prior_mode={self.prior_mode} n_prior={n_prior} n_cov={n_cov}")

    def forward(self, sensor_values, coords, prior=None, tokens=None, cov=None):
        out = self.encoder(sensor_values)
        if self.prior_mode == "retrieval":
            return self.decoder_1(out, coords, prior, tokens)
        if self.prior_mode == "retrieval_tied":
            return self.decoder_1(out, coords, prior, tokens)
        if self.prior_mode == "condition":
            return self.decoder_1(out, coords, prior, cov)
        if self.prior_mode in ("feature", "gate"):
            return self.decoder_1(out, coords, prior)
        return self.decoder_1(out, coords)

    def training_step(self, batch, batch_idx):
        tokens = None
        if len(batch) == 5:
            sensor_values, coords, prior, tokens, field_values = batch
        elif len(batch) == 4:
            sensor_values, coords, prior, field_values = batch
        else:
            sensor_values, coords, field_values = batch; prior = None
        pred = self(sensor_values, coords, prior, tokens)
        loss = F.mse_loss(pred, field_values, reduction="sum")
        dec = self.decoder_1
        if getattr(dec, "last_alpha", None) is not None:
            self.log("alpha", dec.last_alpha.mean(), on_step=False, on_epoch=True,
                     prog_bar=True, batch_size=1)
        if getattr(dec, "last_aux", None) is not None:
            aux_w = float(getattr(self.hparams, "aux_weight", 0.1) or 0.0)
            if aux_w > 0:
                loss = loss + aux_w * F.mse_loss(dec.last_aux, field_values, reduction="sum")
        self.log("train_loss", loss / field_values.numel(), on_step=True,
                 on_epoch=True, prog_bar=True, batch_size=1)
        return loss
