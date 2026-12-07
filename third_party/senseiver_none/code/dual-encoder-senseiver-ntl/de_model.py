"""dual-encoder-senseiver-ntl/de_model.py

``DualEncoderSenseiver`` — inherits ``AblationSenseiver`` (so the brightness-weighted
recon + anomaly-supervision loss, the ``p30 + alpha*sigma_anom*r`` residual head,
prior-dropout and the alpha diagnostics are reused UNCHANGED) and adds:

  * Phase 0.2 — ``use_date_feature``: decoder-side enforcement of the date gate. It lives on
    the DECODER (not on ``model.forward``) because every eval path calls
    ``model.decoder_1(lat, coords, prior)`` directly, bypassing ``model.forward``.

  * Phase 1 — ``dual_encoder``: a second encoder E2 over the prior image, fused with E1's
    latent before the decoder.

        h1 = E1(observed sensor tokens)     [B, 4, 16]
        h2 = E2(prior-image tokens)         [B, 4, 16]     (same architecture as E1)
        h3 = Fusion(h1, h2)                 [B, 4, 16]     (average -> decoder is a drop-in)
        y  = Decoder(h3, query, prior)      = p30 + alpha*sigma*r     (residual head kept ON)

PRIOR-DROPOUT, UNIFIED SCHEME (Invariant 4). Two independent Bernoulli streams:
  * decoder side (inherited, UNCHANGED from B0): the ``f_p`` block is zeroed **per query**
    with p = ``prior_dropout`` (0.3);
  * encoder side (new): the prior image fed to E2 is zeroed **per frame** with
    p = ``e2_prior_dropout`` (0.3).
Independent draws, so per query: both priors present 0.49, only f_p 0.21, only E2 0.21,
neither 0.09. NOTE (reported, not changed): neither stream drops ``p_raw``, the additive
anchor — "prior dropout" has never covered the anchor, only the prior *features*.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

import paths                                              # noqa: F401,E402
from cond_ablation_model import AblationSenseiver         # noqa: E402  decoder_prior_ablations/
from date_gate import DATE_COL, zero_date_column_torch    # noqa: E402  models/
from prior_encoder import PriorEncoder, Fusion, grid_cells  # noqa: E402  models/
from positional import PositionalEncoder                  # noqa: E402  senseiver/


class _DateGatedMixin:
    """Zero the standardised ``p_stale`` column before the decoder reads it. Both consumers
    (query concat and trust gate) slice ``prior[..., :n_prior]``, so one edit gates both."""

    def forward(self, x, coords, prior):
        return super().forward(x, coords, zero_date_column_torch(prior, DATE_COL))


def date_gate_decoder(decoder):
    cls = type(decoder)
    decoder.__class__ = type(f"DateGated{cls.__name__}", (_DateGatedMixin, cls), {})
    return decoder


class DualEncoderSenseiver(AblationSenseiver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        h = self.hparams
        self.use_date_feature = bool(getattr(h, "use_date_feature", True))
        if not self.use_date_feature:
            date_gate_decoder(self.decoder_1)

        self.dual_encoder = bool(getattr(h, "dual_encoder", False))
        self._prior_img = None
        if self.dual_encoder:
            pos_ch = h.space_bands * len(h.image_size) * 2
            self.prior_stride = int(getattr(h, "prior_stride", 1) or 1)
            self.e2_prior_dropout = float(getattr(h, "e2_prior_dropout", 0.3))
            self.fusion_mode = str(getattr(h, "fusion", "average"))
            self.encoder2 = PriorEncoder(
                pos_ch=pos_ch, prior_ch=int(getattr(h, "e2_prior_ch", 1) or 1),
                preproc_ch=h.enc_preproc_ch, num_latents=h.num_latents,
                num_latent_channels=h.enc_num_latent_channels, num_layers=h.num_layers,
                num_cross_attention_heads=h.num_cross_attention_heads,
                num_self_attention_heads=h.enc_num_self_attention_heads,
                num_self_attention_layers_per_block=h.num_self_attention_layers_per_block,
                dropout=h.dropout)
            self.fusion = Fusion(self.fusion_mode, latent_dim=h.enc_num_latent_channels,
                                 heads=h.num_cross_attention_heads, dropout=h.dropout)
            # PE table for the prior grid: the SAME full-grid PE the decoder queries use,
            # sampled at the cell centres (non-persistent: rebuilt deterministically here).
            H, W = int(h.image_size[0]), int(h.image_size[1])
            idx, (nh, nw) = grid_cells(H, W, self.prior_stride)
            full_pe = PositionalEncoder((H, W, 1), h.space_bands).float()
            self.register_buffer("pe_grid", full_pe[torch.as_tensor(idx)], persistent=False)
            self.n_prior_tokens = int(idx.size)
            import numpy as _np
            self.num_params = int(sum(_np.prod(p.size()) for p in self.parameters()
                                      if p.requires_grad))
            print(f"[DualEncoderSenseiver] E2 ON  fusion={self.fusion_mode} "
                  f"stride={self.prior_stride} tokens={self.n_prior_tokens} "
                  f"({nh}x{nw})  e2_prior_dropout={self.e2_prior_dropout}", flush=True)

        print(f"[DualEncoderSenseiver] use_date_feature={self.use_date_feature} "
              f"dual_encoder={self.dual_encoder} decoder={type(self.decoder_1).__name__} "
              f"params={self.num_params}", flush=True)

    # ── encoding ─────────────────────────────────────────────────────────────
    def encode(self, sensor_values, prior_img=None):
        """h3 for the decoder. Single-encoder -> h1; dual -> Fusion(h1, E2(prior image))."""
        h1 = self.encoder(sensor_values)
        if not self.dual_encoder:
            return h1
        if prior_img is None:
            raise ValueError("dual_encoder=True but no prior_img was supplied")
        pv = prior_img if prior_img.dim() == 3 else prior_img.unsqueeze(-1)   # (B, n, ch)
        if self.training and self.e2_prior_dropout > 0:
            keep = (torch.rand(pv.shape[0], device=pv.device) >= self.e2_prior_dropout)
            pv = pv * keep.to(pv.dtype)[:, None, None]      # zeroed prior image, per frame
        h2 = self.encoder2(pv, self.pe_grid)
        return self.fusion(h1, h2)

    def forward(self, sensor_values, coords, prior=None, tokens=None, cov=None):
        if not self.dual_encoder:
            return super().forward(sensor_values, coords, prior, tokens, cov)
        return self.decoder_1(self.encode(sensor_values, self._prior_img), coords, prior)

    def training_step(self, batch, batch_idx):
        """The dual-encoder batch carries a 6th element (the prior image). It is stashed for
        ``forward`` and stripped, so the INHERITED loss runs on the identical 5-tuple — the
        loss is never re-implemented here."""
        if self.dual_encoder:
            self._prior_img = batch[5]
            try:
                return super().training_step(tuple(batch[:5]), batch_idx)
            finally:
                self._prior_img = None
        return super().training_step(batch, batch_idx)
