"""anchor_ntl/model/checkpoint.py — save, load, and convert ANCHOR checkpoints.

A clean checkpoint is one torch file:

    {"format": "anchor-ntl/anchor-v1",
     "config": AnchorConfig.to_dict(),        # architecture + data constants
     "state_dict": {...},                     # Anchor parameters only
     "provenance": {...}}                     # where the weights came from, epoch, seed

``convert_lightning`` turns a checkpoint written by the original experiment code
(fusion-prior-ablation-ntl, FPSenseiver / PyTorch Lightning) into this format. It renames
every tensor to the clean module names and checks that nothing is left over. The original
decoder's trust gate read [embedding, 4 helper statistics]; ANCHOR zeroes those statistics,
so their 4 weight columns multiply zeros and are dropped exactly. Models that used the
statistics, a distance bias or exogenous channels are refused rather than converted wrongly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from anchor_ntl.model.anchor import Anchor, AnchorConfig

FORMAT = "anchor-ntl/anchor-v1"

# legacy E2 channel names -> clean prior-feature names
_E2_NAMES = {"mean": "p30", "mean3x3": "mean3x3", "std3x3": "std3x3", "gradmag": "gradmag",
             "p_std": "p_std30"}


def save(model: Anchor, path, provenance: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "config": model.cfg.to_dict(),
                "state_dict": model.state_dict(), "provenance": provenance or {}}, path)


def load(path, device="cpu") -> tuple[Anchor, dict]:
    """(model in eval mode, provenance) from a clean checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not an {FORMAT} checkpoint (convert it first)")
    model = Anchor(AnchorConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval(), ck.get("provenance", {})


# ── conversion from the original Lightning checkpoints ──────────────────────────────
_RULES = [  # (pattern, replacement) applied in order to every legacy key
    (r"^encoder2\.encoder\.", "prior_encoder."),
    (r"^encoder\.", "obs_encoder."),
    (r"^decoder_1\.", "decoder."),
    (r"\.preproc\.", ".token_proj."),
    (r"\.latent$", ".latents"),
    (r"\.layer_1\.", ".first_round."),
    (r"\.layer_n\.", ".shared_round."),
    (r"_round\.0\.0\.module\.", "_round.read.attn."),
    (r"_round\.0\.1\.module\.", "_round.read.mlp."),
    (r"_round\.1\.(\d+)\.0\.module\.", r"_round.discuss.\1.attn."),
    (r"_round\.1\.(\d+)\.1\.module\.", r"_round.discuss.\1.mlp."),
    (r"^fusion\.attn\.0\.module\.", "fusion.attn."),
    (r"^fusion\.attn\.1\.module\.", "fusion.mlp."),
    (r"^decoder\.cross_attention\.0\.module\.", "decoder.global_read.attn."),
    (r"^decoder\.cross_attention\.1\.module\.", "decoder.global_read.mlp."),
    (r"^decoder\.retr_cross\.0\.module\.", "decoder.local_read.attn."),
    (r"^decoder\.retr_cross\.1\.module\.", "decoder.local_read.mlp."),
    (r"\.attention\.attention\.", ".attention."),
    (r"^decoder\.output$", "decoder.query_vector"),
    (r"^decoder\.fuse_gate$", "decoder.retrieval_gate"),
    (r"^decoder\.postproc\.", "decoder.head."),
    (r"^decoder\.gate\.", "decoder.trust_gate."),
    (r"^decoder\.fp_proj\.", "decoder.fp_mlp."),
    (r"^decoder\.tok_proj\.", "decoder.token_proj."),
]


def _rename(key: str) -> str:
    for pat, rep in _RULES:
        key = re.sub(pat, rep, key)
    return key


def config_from_lightning(h: dict, fp_std_json) -> AnchorConfig:
    """AnchorConfig from the original run's hyper-parameters (+ its f_p standardiser file)."""
    def refuse(why):
        raise ValueError(f"cannot convert this checkpoint exactly: {why}")
    if not h.get("dual_encoder") or h.get("fusion") != "attention":
        refuse("ANCHOR is the dual encoder with attention fusion")
    if int(h.get("n_prior", 0)) and not h.get("drop_stats", False):
        refuse("the helper statistics were live (drop_stats false)")
    if h.get("retr_dist_bias") or h.get("exo_channels") or h.get("dyn_channels"):
        refuse("distance bias / exogenous / dynamic channels are not part of anchor-v1")
    if h.get("encoder_residual") or int(h.get("prior_stride", 1)) != 1:
        refuse("encoder residual / pooled prior image are not part of anchor-v1")
    if int(h.get("latent_size", 1)) != 1 or h.get("dec_preproc_ch"):
        refuse("unexpected decoder query layout")
    fp = json.loads(Path(fp_std_json).read_text())
    return AnchorConfig(
        height=int(h["image_size"][0]), width=int(h["image_size"][1]),
        pos_bands=int(h["space_bands"]), token_width=int(h["enc_preproc_ch"]),
        n_latents=int(h["num_latents"]), latent_width=int(h["enc_num_latent_channels"]),
        n_rounds=int(h["num_layers"]), enc_cross_heads=int(h["num_cross_attention_heads"]),
        enc_self_heads=int(h["enc_num_self_attention_heads"]),
        enc_self_layers=int(h["num_self_attention_layers_per_block"]),
        prior_channels=[_E2_NAMES[c] for c in h.get("e2_channels", ["mean"])],
        fusion_heads=int(h["num_cross_attention_heads"]),
        n_prior_features=int(h.get("n_fp", 0)), fp_width=int(h.get("d_fp", 16)),
        query_width=int(h["dec_num_latent_channels"]),
        reserved_query_channels=int(h.get("n_prior", 0)),
        decoder_heads=int(h["dec_num_cross_attention_heads"]),
        retrieval_k=int(h.get("retr_k", 0)), retrieval_token_width=int(h.get("retr_width", 64)),
        retrieval_heads=int(h.get("retr_heads", 1)),
        residual_head=not bool(h.get("direct_head", False)),
        prior_dropout=float(h.get("prior_dropout", 0.3)),
        e2_dropout=float(h.get("e2_prior_dropout", 0.0)),
        log_lmin=float(h["log_lmin"]), log_lmax=float(h["log_lmax"]),
        sigma_anom=float(h["sigma_anom"]),
        fp_mean=[float(v) for v in fp["mean"]], fp_std=[float(v) for v in fp["std"]])


def convert_lightning(ckpt_path, fp_std_json) -> tuple[Anchor, dict]:
    """(Anchor with the original weights, provenance) from an original Lightning checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    h = dict(ck["hyper_parameters"])
    cfg = config_from_lightning(h, fp_std_json)
    model = Anchor(cfg)
    target = model.state_dict()
    new = {}
    for k, v in ck["state_dict"].items():
        nk = _rename(k)
        if nk == "decoder.trust_gate.weight" and v.shape[1] != target[nk].shape[1]:
            n_stats = v.shape[1] - target[nk].shape[1]
            assert n_stats == int(h.get("n_prior", 0)), (v.shape, target[nk].shape)
            v = v[:, :target[nk].shape[1]]                 # drop the zeroed statistics' columns
        if nk not in target:
            raise KeyError(f"unmapped legacy tensor {k} -> {nk}")
        if tuple(v.shape) != tuple(target[nk].shape):
            raise ValueError(f"shape mismatch {k} {tuple(v.shape)} -> {nk} {tuple(target[nk].shape)}")
        new[nk] = v
    missing = sorted(set(target) - set(new))
    if missing:
        raise KeyError(f"clean tensors with no legacy source: {missing}")
    model.load_state_dict(new, strict=True)
    prov = {"source": str(ckpt_path), "epoch": int(ck.get("epoch", -1)),
            "seed": int(h.get("seed", -1)), "run_name": h.get("run_name"),
            "lightning_version": ck.get("pytorch-lightning_version"),
            "training_recipe": {k: h.get(k) for k in (
                "lr", "max_epochs", "batch_frames", "batch_pixels", "train_mask_min",
                "train_mask_max", "lambda_anom", "lin_loss_weight", "lin_huber_delta",
                "bright_weight", "cmvit_mean", "cmvit_std", "protocol")}}
    return model.eval(), prov
