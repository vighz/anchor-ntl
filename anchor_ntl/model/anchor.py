"""anchor_ntl/model/anchor.py — ANCHOR: the retrieval dual-encoder Senseiver.

    tonight's visible pixels --E1--> h1 (4 x 16) --+
                                                   +-- fusion --> h3 (4 x 16)
    30-night prior image (all pixels) --E2--> h2 --+                 |
                                                                     v
    each hidden pixel: question -> read h3 -> read its K nearest visible pixels -> head -> y

    fusion:  h3 = h1 + Attention(LayerNorm(h1) <- LayerNorm(h2)), then h3 = h3 + MLP(h3)
             (config fusion_mlp: false keeps only the attention step)

``AnchorConfig`` holds every architectural number and the data constants a checkpoint needs
(normalisation, standardisers, anomaly scale), so a saved model is self-describing.
``Anchor.encode`` runs once per scene; ``Anchor.decode`` runs on any block of hidden pixels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from anchor_ntl.model.blocks import CrossAttentionBlock, fourier_positions
from anchor_ntl.model.decoder import PixelDecoder
from anchor_ntl.model.encoders import LatentEncoder


@dataclass
class AnchorConfig:
    # grid and positional code
    height: int = 224
    width: int = 224
    pos_bands: int = 32                        # 4 * 32 = 128 position channels
    # encoders (E1 and E2 share these sizes, not weights)
    token_width: int = 64
    n_latents: int = 4
    latent_width: int = 16
    n_rounds: int = 3
    enc_cross_heads: int = 2
    enc_self_heads: int = 2
    enc_self_layers: int = 3
    prior_channels: list = field(default_factory=lambda: ["p30"])   # E2 image channels
    # (any f_p raster name, or a static daytime plane: anchor_ntl/data/exo_layers.py)
    fusion_heads: int = 2
    fusion_mlp: bool = True                    # False: h3 = h1 + Attention(h1 <- h2) only
    # decoder
    n_prior_features: int = 5                  # f_p in the pixel question (0 = off)
    query_features: list | None = None         # their names; None = the 5 f_p (PRIOR_FEATURES)
    fp_width: int = 16
    query_width: int = 16
    reserved_query_channels: int = 4           # always-zero slots (see decoder.py)
    decoder_heads: int = 1
    retrieval_k: int = 32                      # 0 = no local read
    retrieval_token_width: int = 64
    retrieval_heads: int = 1
    residual_head: bool = True                 # y = p30 + alpha*sigma*r (False: y = r)
    # training-time behaviour
    prior_dropout: float = 0.3                 # per-query zeroing of f_p
    e2_dropout: float = 0.0                    # per-scene zeroing of E2's image
    # data constants (filled from the training data; stored in every checkpoint)
    log_lmin: float = 0.0
    log_lmax: float = 8.240411758422852
    sigma_anom: float = 0.03793291002511978
    fp_mean: list = field(default_factory=lambda: [0.15749099850654602, 0.1574694812297821,
                                                   0.01979435607790947, 0.022657910361886024,
                                                   0.04236443713307381])
    fp_std: list = field(default_factory=lambda: [0.12745416164398193, 0.12459063529968262,
                                                  0.01897807978093624, 0.024355676025152206,
                                                  0.018603986129164696])

    def __post_init__(self):
        if self.query_features is not None and self.n_prior_features != len(self.query_features):
            raise ValueError(f"n_prior_features {self.n_prior_features} != "
                             f"{len(self.query_features)} query_features")

    @property
    def pos_width(self) -> int:
        return 4 * self.pos_bands

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AnchorConfig":
        known = cls.__dataclass_fields__
        unknown = set(d) - set(known)
        if unknown:
            raise ValueError(f"unknown AnchorConfig keys: {sorted(unknown)}")
        return cls(**d)


class Anchor(nn.Module):
    def __init__(self, cfg: AnchorConfig):
        super().__init__()
        self.cfg = cfg
        pw = cfg.pos_width
        enc = dict(token_width=cfg.token_width, n_latents=cfg.n_latents,
                   latent_width=cfg.latent_width, n_rounds=cfg.n_rounds,
                   n_cross_heads=cfg.enc_cross_heads, n_self_heads=cfg.enc_self_heads,
                   n_self_layers=cfg.enc_self_layers)
        self.obs_encoder = LatentEncoder(1 + pw, **enc)
        self.prior_encoder = LatentEncoder(len(cfg.prior_channels) + pw, **enc)
        self.fusion = CrossAttentionBlock(cfg.latent_width, cfg.latent_width, cfg.fusion_heads,
                                          use_mlp=cfg.fusion_mlp)
        self.decoder = PixelDecoder(
            pos_width=pw, latent_width=cfg.latent_width, n_prior_features=cfg.n_prior_features,
            fp_width=cfg.fp_width, query_width=cfg.query_width,
            reserved_query_channels=cfg.reserved_query_channels,
            global_heads=cfg.decoder_heads, retrieval_k=cfg.retrieval_k,
            token_width=cfg.retrieval_token_width, local_heads=cfg.retrieval_heads,
            sigma_anom=cfg.sigma_anom, prior_dropout=cfg.prior_dropout,
            residual_head=cfg.residual_head)
        # fixed position code of every grid cell (rebuilt, never stored in checkpoints)
        self.register_buffer("positions", fourier_positions(cfg.height, cfg.width,
                                                            cfg.pos_bands), persistent=False)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, obs_tokens: torch.Tensor, prior_image: torch.Tensor) -> torch.Tensor:
        """obs_tokens (B, n_visible, 1 + pos): [value, position code] per visible pixel.
        prior_image (B, H*W, n_prior_channels): standardised prior channels, row-major.
        Returns the fused night summary h3 (B, n_latents, latent_width)."""
        h1 = self.obs_encoder(obs_tokens)
        if self.training and self.cfg.e2_dropout > 0:
            keep = torch.rand(prior_image.shape[0], device=prior_image.device) >= self.cfg.e2_dropout
            prior_image = prior_image * keep.to(prior_image.dtype)[:, None, None]
        pos = self.positions.unsqueeze(0).expand(prior_image.shape[0], -1, -1)
        h2 = self.prior_encoder(torch.cat([prior_image, pos], dim=-1))
        return self.fusion(h1, h2)

    def decode(self, latent, query_idx, prior_features, p30, tokens=None):
        """query_idx (B, nq) flat pixel indices of the hidden pixels; see PixelDecoder."""
        return self.decoder(latent, self.positions[query_idx], prior_features, p30, tokens)
