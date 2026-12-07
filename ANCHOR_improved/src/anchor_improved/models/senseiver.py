"""anchor_improved/models/senseiver.py — the base Senseiver (Santos et al. 2023, Nat. Mach. Intell. 5:1317)
as a baseline inside the ANCHOR_improved training / evaluation framework.

The network is the OFFICIAL code, imported unchanged from ``senseiver/model.py`` (the Zenodo 8364148 /
github.com/OrchardLANL/Senseiver release, Perceiver-IO derived): ``Encoder`` and ``Decoder``. This file
only builds the token and query tensors the official forward expects from an ANCHOR_improved batch:

  sensor token  E0 = [value ⊕ PE(position)]  for every VISIBLE pixel of the target night (paper eq 6),
                value = normalised log radiance (the ANCHOR target transform), PE = the official
                ``PositionalEncoder`` (Nf = space_bands sine / cosine frequencies per axis, eq 1)
  encoder       Linear(E0) -> Nc (eq 7); attention block 1, then block 2 applied (num_layers - 1) times
                with SHARED weights (eqs 8-10); each block = cross-attention from the N_Qin x Nc latent
                array to the tokens, then ``self_attn_layers_per_block`` self-attention layers
  decoder       D0 = [PE(query) ⊕ q_out] (eq 11), Linear -> Nc (eq 12, dec_preproc_ch), single-head
                cross-attention to the latents (eq 13), Linear -> 1 (eq 14)

Inputs read from the batch: ``vals[:, 0]``, ``masks[:, 0]`` (the target night, visible pixels only; hidden
pixels are zeroed AND unmasked by SceneBuilder.build, asserted there) and ``query``. Nothing else: no P30,
no history night, no retrieval, no auxiliary channel. A night's tokens vary in number, so a batch is padded
and the padding is excluded with the official ``pad_mask`` (key_padding_mask) argument.

Output contract (as AnchorImproved): {"y": normalised prediction, "r": zeros, "alpha": ones}; ``encode`` /
``decode`` let ``evaluate.model_predictor`` decode queries in blocks.

Not part of ANCHOR. This is the plain Senseiver baseline row of the paper, retrained in this
framework under ANCHOR's protocol (configs/experiments/senseiver/Senseiver.yaml and
configs/experiments/cities/Senseiver_FT_<city>.yaml).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[4]          # release: anchor-ntl/ ; original: the workspace
# The official Senseiver code, unchanged: <workspace>/senseiver in the original layout. In the release it
# is the byte-identical copy vendored in third_party/senseiver_none/code/senseiver (model.py sha256
# 97cd0a1a..., positional.py e69a5e2a...; see third_party/senseiver_none/PROVENANCE.json).
_SENSEIVER = _ROOT / "senseiver"
if not (_SENSEIVER / "model.py").is_file():
    _SENSEIVER = _ROOT / "third_party" / "senseiver_none" / "code" / "senseiver"


def _load(name: str, fname: str):
    """Import an official file by path under a unique module name (``model`` is too generic for sys.path)."""
    spec = importlib.util.spec_from_file_location(name, _SENSEIVER / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_official = _load("senseiver_official_model", "model.py")
Encoder, Decoder = _official.Encoder, _official.Decoder                  # unmodified
PositionalEncoder = _load("senseiver_official_positional", "positional.py").PositionalEncoder


class SenseiverBaseline(nn.Module):
    def __init__(self, cfg, dims: dict):
        super().__init__()
        s = cfg.model.senseiver
        H, W = int(dims["H"]), int(dims["W"])
        pe = PositionalEncoder((H, W, 1), int(s["space_bands"])).float()      # (H*W, 2 * 2 * Nf), row-major
        self.register_buffer("pe", pe, persistent=False)
        pe_ch = int(pe.shape[1])
        self.encoder = Encoder(input_ch=1 + pe_ch, preproc_ch=int(s["preproc_ch"]),
                               num_latents=int(s["num_latents"]), num_latent_channels=int(s["latent_channels"]),
                               num_layers=int(s["num_layers"]), num_cross_attention_heads=int(s["cross_heads"]),
                               num_self_attention_heads=int(s["self_heads"]),
                               num_self_attention_layers_per_block=int(s["self_attn_layers_per_block"]),
                               dropout=0.0)
        self.decoder = Decoder(ff_channels=pe_ch, preproc_ch=s.get("dec_preproc_ch"),
                               num_latent_channels=int(s["latent_channels"]), latent_size=1, num_output_channels=1,
                               num_cross_attention_heads=int(s["dec_cross_heads"]), dropout=0.0)
        self.retr = None                     # trainer / diagnostics probe these attributes
        self.head = None

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def tokens(self, b):
        """Visible target-night pixels -> padded token tensor (B, n, 1 + pe_ch) and pad mask (True = pad)."""
        v = b["vals"][:, 0].flatten(1)
        m = b["masks"][:, 0].flatten(1) > 0
        cnt = m.sum(1)
        n = max(int(cnt.max()), 1)
        idx = torch.argsort((~m).to(torch.uint8), dim=1, stable=True)[:, :n]     # visible pixels first, in raster order
        pad = torch.arange(n, device=v.device)[None] >= cnt[:, None]
        pad[cnt == 0, 0] = False             # a night with no visible pixel keeps one zero token (no all-masked softmax)
        val = torch.where(pad, torch.zeros_like(v[:, :1]).expand(-1, n), v.gather(1, idx))
        return torch.cat([val[..., None], self.pe[idx]], -1), pad

    def encode(self, b):
        tok, pad = self.tokens(b)
        return {"z": self.encoder(tok, pad_mask=pad)}

    def decode(self, ctx, b, sl=slice(None)):
        q = b["query"][:, sl]
        y = self.decoder(ctx["z"], self.pe[q])
        return {"y": y, "r": torch.zeros_like(y), "alpha": torch.ones_like(y)}

    def forward(self, b):
        return self.decode(self.encode(b), b)
