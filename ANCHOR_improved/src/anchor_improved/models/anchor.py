"""anchor_improved/models/anchor.py — ANCHOR_improved: E1 + E2 + per-query fusion + retrieval.

    encode(b)  -> context: F1 (+ h1), F2 pyramid (+ h2 -> h3), e_time      (once per scene)
    decode(ctx, b, sl) -> {"y", "r", "alpha"} for the queries in slice sl (any block size)

The forward output matches the established loss contract (anchor_ntl.model.loss.anchor_loss
reads out["y"], out["r"]). P30 enters as: the exact-grid output anchor (always), E2 input
channel(s) (when E2 is on), the neighbour residual delta (arithmetic only), and the query scalar
MLP only in the labelled C02 / *_WITH_SCALAR controls.

Paper model (ANCHOR = configuration S20E2s, 33,843 parameters; docs/ARCHITECTURE.md). With
that configuration: time_features [] and no weather features, so self.time and self.weather are
None; e2.enabled with global_latent false and dense_fusion none, so self.fuse and self.dfuse are
None and encode() returns F1, the E2 pyramid [F2_56, F2_28] and h = h1; retrieval_kind
resid_rawy, so self.retr is the target-night local read; the head is the P30 anchor with the
alpha gate and no dual anchor. decode() therefore computes emb0 = QueryDecoder(...),
emb = Retrieval(emb0, ...) and y = P30(x) + alpha * sigma * r. The same-input variant
(ANCHOR_composite) is the same network with data.prior = last30.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from anchor_improved.data import time_features
from anchor_improved.models.blocks import MHA
from anchor_improved.models.e1_dynamic import E1Dynamic
from anchor_improved.models.e2_auxiliary import E2Auxiliary
from anchor_improved.models.fusion import DeformFusion
from anchor_improved.models.head import PriorAnchoredHead
from anchor_improved.models.query_decoder import QueryDecoder
from anchor_improved.models.retrieval import Retrieval
from anchor_improved.models.temporal import TimeEmbed, WeatherEmbed


class AnchorImproved(nn.Module):
    def __init__(self, cfg, dims: dict):
        """dims: n_aux, aux_names, n_early, n_weather, km_dy, km_dx_row, H, W."""
        super().__init__()
        self.cfg = cfg
        m, dd = cfg.model, cfg.data
        H, W = dims["H"], dims["W"]
        self.time = None
        tdim = 0
        if dd.time_features:
            tdim = int(m.query.time_dim)
            self.time = TimeEmbed(time_features.dim(dd.time_features), tdim)
        self.has_p2 = dd.get("prior2", "none") != "none"
        self.e1 = E1Dynamic(cfg, int(dd.frames), bool(dd.e1_residual_input), dims.get("n_early", 0), tdim,
                            n_priors=2 if self.has_p2 else 1)
        self.e2 = None
        e2_dim = 0
        if m.e2.enabled:
            names = dims["aux_names"]
            aef = [i for i, n in enumerate(names) if n.startswith("aef") and n[3:].isdigit()]
            self.e2 = E2Auxiliary(cfg, dims["n_aux"], aef, int(m.e2.aef_projection))
            e2_dim = self.e2.out_dim()
        self.dfuse = None
        if m.e2.enabled and m.e2.get("dense_fusion", "none") == "deform":   # N8: F1 tokens attend the F2 pyramid
            self.dfuse = DeformFusion(int(m.e1.dim), list(m.e2.pyramid), int(m.e2.dense_fusion_heads),
                                      int(m.e2.dense_fusion_points))
        self.weather = WeatherEmbed(dims["n_weather"], int(m.query.weather_dim)) if dims.get("n_weather") else None
        wdim = int(m.query.weather_dim) if self.weather is not None else 0
        latent_dim = 0
        self.fuse = None
        if m.e1.latent_count:
            latent_dim = int(m.e1.latent_dim)
            if m.e2.enabled and m.e2.global_latent:
                assert int(m.e2.global_latent_dim) == latent_dim
                self.fuse = MHA(latent_dim, 2)                     # h3 = h1 + MHA(h1, h2, h2)
        self.query = QueryDecoder(cfg, H, W, int(m.e1.dim), e2_dim, tdim, wdim, latent_dim)
        self.retr = None
        if dd.retrieval_kind != "none":
            self.retr = Retrieval(cfg, dd.retrieval_kind, dims["km_dy"], dims["km_dx_row"], H, W, int(m.query.pos_bands),
                                  prior2=self.has_p2)
        self.head = PriorAnchoredHead(int(m.query.dim), float(m.head.sigma), bool(m.head.alpha_gate),
                                      dual=bool(m.head.get("dual_anchor", False)),
                                      anchor=str(m.head.get("anchor", "p30")),
                                      direct_base=float(m.head.get("direct_base", 0.0)),
                                      rnorm_sd=dims.get("rnorm_sd"))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, b):
        e_time = self.time(b["tfeat"]) if self.time is not None else None
        F1, h1, _ = self.e1(b["vals"], b["masks"], b["offsets"], b["p30map"], b.get("early"), e_time, b["frame_cal"],
                            b.get("p2map"))
        F2, h = [], h1
        if self.e2 is not None:
            F2, h2 = self.e2(b["aux"])
            if self.fuse is not None:
                h = h1 + self.fuse(h1, h2)
            if self.dfuse is not None:
                F1 = self.dfuse(F1, F2)
        return {"F1": F1, "F2": F2, "h": h, "e_time": e_time}

    def decode(self, ctx, b, sl=slice(None)):
        q = b["query"][:, sl]
        ew = self.weather(b["wq"][:, sl]) if self.weather is not None else None
        emb = self.query(q, ctx["F1"], ctx["F2"], b["p30z"][:, sl], ctx["e_time"], ew, ctx["h"])
        if self.retr is not None:
            nb = {k: b[k][:, sl] for k in ("nbr_idx", "nbr_val", "nbr_p30", "nbr_dt", "nbr_q", "nbr_valid", "nbr_p2") if k in b}
            emb = self.retr(emb, q, nb)
        return self.head(emb, b["p30q"][:, sl], b["p2q"][:, sl] if "p2q" in b else None)

    def forward(self, b):
        return self.decode(self.encode(b), b)
