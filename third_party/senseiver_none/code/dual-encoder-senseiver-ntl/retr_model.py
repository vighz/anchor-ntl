"""dual-encoder-senseiver-ntl/retr_model.py

``RetrievalSenseiver`` — inherits ``DualEncoderSenseiver`` (so the strict anchor, the
brightness-weighted recon + anomaly-supervision loss, the ``p30 + alpha*sigma_anom*r``
residual head, prior-dropout, the date gate and the alpha diagnostics are all reused
UNCHANGED) and swaps ``decoder_1`` for ``QueryRetrievalDecoder`` when ``retr_k > 0``.
With ``retr_k = 0`` it *is* B0_strict — the same class, the same code path, only without the
retrieval block — which is what makes the re-baseline apples-to-apples.

The model owns TOKEN ASSEMBLY. The loader ships compact per-neighbour arrays; the
128-channel positional encoding is gathered here on the GPU from a cached full-grid table
(the same table the decoder queries use, so tokens and queries share one coordinate frame):

    residual  [ v, p30(nbr), v - p30(nbr), PE(nbr), dy/S, dx/S, dist/S ]
    raw       [ v,                        PE(nbr), dy/S, dx/S, dist/S ]

A neighbour is by construction an OBSERVED pixel at frame t, so ``v`` is real data and
``v - p30`` is a genuinely observed local anomaly — the quantity the residual head predicts
at the query. No target value can enter a token: query pixels are held out of ``s_idx``.

``forward`` reads the assembled tokens from ``self._tokens`` when they are not passed
explicitly, because the inherited loss calls ``self(sensor_in, coords, prior)`` with three
arguments. ``training_step`` stashes them, strips the extra batch slots and delegates, so
the loss is never re-implemented here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths                                              # noqa: F401,E402
from de_model import DualEncoderSenseiver                # noqa: E402
from date_gate import DATE_COL, zero_date_column_torch    # noqa: E402  models/
from retrieval_decoder import QueryRetrievalDecoder       # noqa: E402  models/
from positional import PositionalEncoder                  # noqa: E402  senseiver/


class _RetrDateGatedMixin:
    """``de_model._DateGatedMixin`` for a decoder whose ``forward`` also takes ``tokens``.

    Same gate, same single edit point: both consumers of the date column (the decoder query
    and the trust gate) slice ``prior[..., :n_prior]``, so zeroing the standardised
    ``p_stale`` column here gates it out of both. de_model.py is left untouched."""

    def forward(self, x, coords, prior, *a, **kw):
        return super().forward(x, coords, zero_date_column_torch(prior, DATE_COL), *a, **kw)


def retr_date_gate_decoder(decoder):
    cls = type(decoder)
    decoder.__class__ = type(f"DateGated{cls.__name__}", (_RetrDateGatedMixin, cls), {})
    return decoder


class RetrievalSenseiver(DualEncoderSenseiver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        h = self.hparams
        self.retr_k = int(getattr(h, "retr_k", 0) or 0)
        self.retr_token = str(getattr(h, "retr_token", "residual")).lower()
        self._tokens = None
        if self.retr_k <= 0:
            print("[RetrievalSenseiver] retr_k=0 — plain V-A decoder (re-baseline arm), "
                  f"params={self.num_params}", flush=True)
            return

        pos_ch = h.space_bands * len(h.image_size) * 2
        H, W = int(h.image_size[0]), int(h.image_size[1])
        self.decoder_1 = QueryRetrievalDecoder(
            ff_channels=pos_ch, n_prior=int(getattr(h, "n_prior", 0) or 0),
            n_fp=int(getattr(h, "n_fp", 0) or 0), d_fp=int(getattr(h, "d_fp", 16) or 16),
            retr_token_ch=int(h.retr_token_ch),
            retr_width=int(getattr(h, "retr_width", 0) or 0),
            retr_heads=int(getattr(h, "retr_heads", 1) or 1),
            retr_dropout=float(getattr(h, "retr_dropout", 0.0)),
            preproc_ch=h.dec_preproc_ch, num_latent_channels=h.dec_num_latent_channels,
            latent_size=h.latent_size, num_output_channels=h.im_ch,
            num_cross_attention_heads=h.dec_num_cross_attention_heads, dropout=h.dropout,
            sigma_anom=float(getattr(h, "sigma_anom", 1.0)),
            prior_dropout=float(getattr(h, "prior_dropout", 0.3)))
        if not self.use_date_feature:
            retr_date_gate_decoder(self.decoder_1)

        # the full-grid Fourier PE the decoder queries use (non-persistent: rebuilt here)
        self.register_buffer("pe_full",
                             PositionalEncoder((H, W, 1), h.space_bands).float(),
                             persistent=False)
        self.num_params = int(sum(np.prod(p.size()) for p in self.parameters()
                                  if p.requires_grad))
        print(f"[RetrievalSenseiver] RETRIEVAL ON  K={self.retr_k} token={self.retr_token} "
              f"token_ch={int(h.retr_token_ch)} width={self.decoder_1.retr_width} "
              f"heads={self.decoder_1.retr_heads} "
              f"retr_dropout={self.decoder_1.retr_dropout} "
              f"anchor={getattr(h, 'anchor', 'inclusive')} params={self.num_params}",
              flush=True)

    # ── token assembly ──────────────────────────────────────────────────────
    def tokens_from(self, nbr_idx, nbr_val, nbr_p30, nbr_geo):
        """(B, n_q, K, token_ch) from the loader's compact neighbour arrays."""
        v = nbr_val.unsqueeze(-1)
        parts = [v]
        if self.retr_token == "residual":
            p30 = nbr_p30.unsqueeze(-1)
            parts += [p30, v - p30]
        parts += [self.pe_full[nbr_idx], nbr_geo]
        return torch.cat(parts, dim=-1)

    # ── forward / training ──────────────────────────────────────────────────
    def forward(self, sensor_values, coords, prior=None, tokens=None, cov=None):
        if self.retr_k <= 0:
            return super().forward(sensor_values, coords, prior, tokens, cov)
        tok = self._tokens if tokens is None else tokens
        if tok is None:
            raise ValueError("retrieval model called without tokens (stash them in "
                             "`self._tokens` or pass `tokens=`)")
        lat = self.encode(sensor_values, self._prior_img if self.dual_encoder else None)
        return self.decoder_1(lat, coords, prior, tok)

    def training_step(self, batch, batch_idx):
        # batch = (sensor, coords, field, p, prior, prior_img?, nbr_idx, nbr_val,
        #          nbr_p30, nbr_geo)  -- the inherited loss only ever sees the first five.
        try:
            if self.dual_encoder:
                self._prior_img = batch[5]
            if self.retr_k > 0:
                self._tokens = self.tokens_from(batch[6], batch[7], batch[8], batch[9])
            # AblationSenseiver.training_step -> CondSenseiver's gated-residual loss
            return super(DualEncoderSenseiver, self).training_step(tuple(batch[:5]),
                                                                   batch_idx)
        finally:
            self._tokens = None
            self._prior_img = None
