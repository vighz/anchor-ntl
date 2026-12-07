"""
knn/knn_decoders.py

kNN-prior-augmented decoders (DATA-AGNOSTIC — these are pure nn.Modules and work
on gridded Senseiver data exactly as they did on the CPT point cloud). They wrap
the *unchanged* original Senseiver ``Decoder`` from ``senseiver/model.py``.

Three modes, selected by the model wrapper (see knn/senseiver_knn.py):

  Variant A — KNNDecoder      : prior stats concatenated into the decoder query.
  Variant D — GatedKNNDecoder : ŷ = p + α(x)·r_net  (prior = additive mean,
                                net learns a gated correction; safe fallback).
  Variant B — RetrievalDecoder: Variant D + a second cross-attention stream over
                                the k neighbour tokens [val, Δcoords..., dist],
                                with a deep-supervision aux head.

The "prior" tensor threaded in is (B, N_q, n_prior + 1): columns [:n_prior] are
standardised stats for the query/gate, the last column is the RAW prior mean p
(in the model's target space) used by D/B as the additive mean function.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

# make ../senseiver importable so we reuse the ORIGINAL Decoder + attention layer
_SENSEIVER_DIR = Path(__file__).resolve().parent.parent / "senseiver"
if str(_SENSEIVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SENSEIVER_DIR))

_KNN_DIR = Path(__file__).resolve().parent
if str(_KNN_DIR) not in sys.path:
    sys.path.insert(0, str(_KNN_DIR))

from einops import repeat                                  # noqa: E402
from model import Decoder, cross_attention_layer           # noqa: E402
from film import FiLM                                      # noqa: E402  knn/film.py


class KNNDecoder(Decoder):
    """Variant A: original Decoder widened by n_prior standardised query channels."""

    def __init__(self, ff_channels, n_prior, **kwargs):
        super().__init__(ff_channels=ff_channels + n_prior, **kwargs)
        self.n_prior = int(n_prior)

    def _embed(self, x, coords, prior):
        b, *_ = x.shape
        output = repeat(self.output, "... -> b ...", b=b)
        output = torch.repeat_interleave(output, coords.shape[1], axis=1)
        if self.n_prior > 0:
            output = torch.cat([coords, prior[..., :self.n_prior], output], axis=-1)
        else:
            output = torch.cat([coords, output], axis=-1)
        if self.preproc:
            output = self.preproc(output)
        return self.cross_attention(output, x)

    def forward(self, x, coords, prior=None):
        return self.postproc(self._embed(x, coords, prior))


class GatedKNNDecoder(KNNDecoder):
    """Variant D: ŷ = p(x) + α(x)·r_net(x) with a learned per-query gate."""

    def __init__(self, ff_channels, n_prior, **kwargs):
        super().__init__(ff_channels, n_prior, **kwargs)
        q_in = self.postproc.in_features
        self.gate = nn.Linear(q_in + n_prior, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)              # α = sigmoid(0) = 0.5 at init
        self.last_alpha = None

    def forward(self, x, coords, prior):
        emb = self._embed(x, coords, prior)
        r = self.postproc(emb)
        stats = prior[..., :self.n_prior]
        p_raw = prior[..., self.n_prior:self.n_prior + 1]
        alpha = torch.sigmoid(self.gate(torch.cat([emb, stats], axis=-1)))
        self.last_alpha = alpha.detach()
        return p_raw + alpha * r


class RetrievalDecoder(GatedKNNDecoder):
    """Variant B: gated prior mean + a retrieval cross-attention stream.

    ``tokens`` is (B, N_q, k_r, token_channels) = the per-query neighbour set
    [value, Δcoord..., dist]. A small Perceiver encoder distils L_r retrieval
    latents per query that the decoder attends to, on top of the global latents.
    A deep-supervision head predicts the field from the retrieval latents alone.
    """

    def __init__(self, ff_channels, n_prior, token_channels=4,
                 n_retrieval_latents=4, retr_heads=2, **kwargs):
        super().__init__(ff_channels, n_prior, **kwargs)
        d = self.postproc.in_features
        dropout = float(kwargs.get("dropout", 0.0))
        # the decoder embedding width d depends on pos_ch + n_prior + latent (+
        # optional dec_preproc) and may not be divisible by retr_heads — fall back
        # to single-head attention rather than crash on odd widths.
        if d % retr_heads != 0:
            retr_heads = 1
        self.token_proj = nn.Linear(token_channels, d)
        self.retr_latents = nn.Parameter(torch.empty(n_retrieval_latents, d))
        with torch.no_grad():
            self.retr_latents.normal_(0.0, 0.02).clamp_(-2.0, 2.0)
        self.retr_cross = cross_attention_layer(
            num_q_channels=d, num_kv_channels=d, num_heads=retr_heads, dropout=dropout)
        self.dec_cross2 = cross_attention_layer(
            num_q_channels=d, num_kv_channels=d, num_heads=retr_heads, dropout=dropout)
        self.aux_head = nn.Linear(d, self.postproc.out_features)
        self.last_aux = None

    def forward(self, x, coords, prior, tokens=None):
        emb0 = self._embed(x, coords, prior)
        b, nq, d = emb0.shape
        # per-query retrieval encoder (flatten batch*query so each query gets its set)
        tok = self.token_proj(tokens.reshape(b * nq, tokens.shape[-2], tokens.shape[-1]))
        lat = repeat(self.retr_latents, "l d -> n l d", n=b * nq)
        lat = self.retr_cross(lat, tok)
        emb1 = self.dec_cross2(emb0.reshape(b * nq, 1, d), lat).reshape(b, nq, d)
        emb = emb0 + emb1
        r = self.postproc(emb)
        stats = prior[..., :self.n_prior]
        p_raw = prior[..., self.n_prior:self.n_prior + 1]
        alpha = torch.sigmoid(self.gate(torch.cat([emb, stats], axis=-1)))
        self.last_alpha = alpha.detach()
        self.last_aux = self.aux_head(lat.mean(dim=1)).reshape(b, nq, -1)
        return p_raw + alpha * r


class ConditionedKNNDecoder(GatedKNNDecoder):
    """Variant C: gate + FiLM conditioning of the decoder representation.

    Generalises the scalar gate (``ŷ = p + α·r``): a per-query context vector
    ``c = [standardised prior stats (+ optional per-frame covariates)]`` drives FiLM
    (γ, β) that modulates the decoder embedding *before* the output projection, at the
    single decoder attention block. FiLM is identity at init (see knn/film.py), so this
    starts numerically identical to ``gate`` and can only diverge as it learns.

    ``n_cov`` extra context channels (e.g. timestamp covariates) are appended to the
    stats when a ``cov`` tensor (B, N_q, n_cov) is threaded through ``forward``.
    """

    def __init__(self, ff_channels, n_prior, n_cov=0, **kwargs):
        super().__init__(ff_channels, n_prior, **kwargs)
        self.n_cov = int(n_cov)
        n_ctx = int(n_prior) + self.n_cov
        d = self.postproc.in_features
        self.film = FiLM(n_ctx, d)

    def forward(self, x, coords, prior, cov=None):
        emb = self._embed(x, coords, prior)
        stats = prior[..., :self.n_prior]
        c = stats
        if self.n_cov:
            assert cov is not None, "condition decoder built with n_cov>0 but cov=None"
            c = torch.cat([c, cov], axis=-1) if self.n_prior > 0 else cov
        emb = self.film(emb, c)
        r = self.postproc(emb)
        p_raw = prior[..., self.n_prior:self.n_prior + 1]
        alpha = torch.sigmoid(self.gate(torch.cat([emb, stats], axis=-1)))
        self.last_alpha = alpha.detach()
        return p_raw + alpha * r


class RetrievalTiedDecoder(GatedKNNDecoder):
    """Variant B2: retrieval stream with two fixes for ``RetrievalDecoder``'s overfitting.

    (a) WEIGHT-TYING — the neighbour-token projection is the *same* ``nn.Linear`` as the
        real sensor-encoding projection (``encoder.preproc``), passed in by reference.
        Neighbour tokens carry the identical input layout as a real sensor
        ``[value, PE(pos)]`` (channels ``1 + pos_ch``), so they go through the exact
        learned sensor embedding — an inductive bias against memorising.
    (b) RELATIVE VALUE — the token value is ``value_delta = nbr_value − p_idw`` (the
        query's IDW mean), so the pathway cannot key off absolute values.

    ``tokens`` is therefore (B, N_q, k, 1 + pos_ch). Retrieval latents live at the shared
    embedding width ``emb_ch = encoder.preproc.out_features``.
    """

    def __init__(self, ff_channels, n_prior, sensor_proj=None,
                 n_retrieval_latents=4, retr_heads=2, **kwargs):
        super().__init__(ff_channels, n_prior, **kwargs)
        if sensor_proj is None:
            raise ValueError("retrieval_tied needs enc_preproc_ch>0 to tie the sensor "
                             "projection (encoder.preproc is None)")
        d = self.postproc.in_features
        emb_ch = sensor_proj.out_features
        dropout = float(kwargs.get("dropout", 0.0))
        # both cross-attentions require embed_dim (= num_q_channels) divisible by heads;
        # dec_cross2's query is width d, retr_cross's query is width emb_ch.
        if d % retr_heads != 0 or emb_ch % retr_heads != 0:
            retr_heads = 1
        self.sensor_proj = sensor_proj                       # SHARED (weight-tied)
        self.retr_latents = nn.Parameter(torch.empty(n_retrieval_latents, emb_ch))
        with torch.no_grad():
            self.retr_latents.normal_(0.0, 0.02).clamp_(-2.0, 2.0)
        self.retr_cross = cross_attention_layer(
            num_q_channels=emb_ch, num_kv_channels=emb_ch, num_heads=retr_heads,
            dropout=dropout)
        self.dec_cross2 = cross_attention_layer(
            num_q_channels=d, num_kv_channels=emb_ch, num_heads=retr_heads,
            dropout=dropout)
        self.aux_head = nn.Linear(emb_ch, self.postproc.out_features)
        self.last_aux = None

    def forward(self, x, coords, prior, tokens=None):
        emb0 = self._embed(x, coords, prior)
        b, nq, d = emb0.shape
        # neighbour tokens [value_delta, PE] -> SHARED sensor projection -> emb_ch
        tok = self.sensor_proj(tokens.reshape(b * nq, tokens.shape[-2], tokens.shape[-1]))
        lat = repeat(self.retr_latents, "l e -> n l e", n=b * nq)
        lat = self.retr_cross(lat, tok)
        emb1 = self.dec_cross2(emb0.reshape(b * nq, 1, d), lat).reshape(b, nq, d)
        emb = emb0 + emb1
        r = self.postproc(emb)
        stats = prior[..., :self.n_prior]
        p_raw = prior[..., self.n_prior:self.n_prior + 1]
        alpha = torch.sigmoid(self.gate(torch.cat([emb, stats], axis=-1)))
        self.last_alpha = alpha.detach()
        self.last_aux = self.aux_head(lat.mean(dim=1)).reshape(b, nq, -1)
        return p_raw + alpha * r
