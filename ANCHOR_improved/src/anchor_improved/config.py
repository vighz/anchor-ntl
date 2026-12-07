"""anchor_improved/config.py — load, validate and hash experiment configs.

A config is base.yaml with an experiment file's overrides applied section by section
(``base: <relative path>``). Every override key must already exist in base.yaml; nested
sections are merged recursively. The resolved dict is hashed (sha256 of canonical JSON
without the descriptive experiment fields) so identical models share one hash.

Resolved config hashes of the released checkpoints: ANCHOR (S20E2s) 03eccf1f7353aba4, the
same-input variant (ANCHOR_composite) 738731947da874b0; checkpoints/paper/MANIFEST.json lists
all 36, and tests/test_paper_release.py recomputes them.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

from anchor_improved.paths import CONFIGS

DESCRIPTIVE = ("id", "variant", "phase", "description", "run_mode")
# keys added after the first matrix: hashed only when they differ from these defaults, so every
# earlier run keeps its hash (and its resume / alias identity). (section, ..., key) -> default
LATE_DEFAULTS = {("train", "lr_schedule"): "constant", ("train", "lr_tail_start"): 0, ("train", "lr_min"): 0.0,
                 ("model", "e2", "dense_fusion"): "none", ("model", "e2", "dense_fusion_heads"): 4,
                 ("model", "e2", "dense_fusion_points"): 4, ("model", "e1", "pos_embed"): "learned",
                 ("data", "prior"): "p30", ("data", "prior2"): "none", ("model", "head", "dual_anchor"): False,
                 ("model", "head", "anchor"): "p30", ("model", "head", "direct_base"): 0.0,
                 ("model", "e2", "stem_channels"): [32, 48], ("data", "feature_fit_nights"): 48,
                 ("data", "radiance_norm"): "fixed",
                 ("train", "select_by"): "loss", ("loss", "recon_w"): 1.0, ("loss", "lin_kind"): "huber",
                 ("loss", "lin_bweight"): "sigmoid", ("loss", "tweedie_w"): 0.0, ("loss", "tweedie_p"): 1.5,
                 ("loss", "boxcox_w"): 0.0, ("loss", "boxcox_lambda"): 0.5, ("loss", "nse_w"): 0.0,
                 # Senseiver baseline (2026-11-29)
                 ("model", "arch"): "anchor", ("loss", "kind"): "anchor", ("train", "early_stop_patience"): 0,
                 ("model", "senseiver"): {"space_bands": 32, "preproc_ch": 16, "num_latents": 32, "latent_channels": 16,
                                          "num_layers": 3, "self_attn_layers_per_block": 3, "cross_heads": 2,
                                          "self_heads": 2, "dec_preproc_ch": 16, "dec_cross_heads": 1}}
# keys a continuation (--init-from) may change relative to its source run
CONTINUATION_KEYS = ("epochs", "lr_schedule", "lr_tail_start", "lr_min")


class Cfg(dict):
    """dict with attribute access (nested)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    __setattr__ = dict.__setitem__


def _merge_strict(base: dict, over: dict, where: str):
    for k, v in over.items():
        if k not in base:
            raise ValueError(f"unknown config key {where}{k!r} (not in base.yaml)")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"{where}{k} must be a mapping")
            _merge_strict(base[k], v, f"{where}{k}.")
        else:
            base[k] = v


def _read(path: Path) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    if "base" in d:
        parent = _read((Path(path).parent / d.pop("base")).resolve())
        _merge_strict(parent, d, "")
        return parent
    return d


def load(path) -> Cfg:
    path = Path(path)
    if path.resolve() == (CONFIGS / "base.yaml").resolve():
        d = _read(path)
    else:
        d = _read(path)
        if "experiment" not in d:
            raise ValueError(f"{path}: not a resolved experiment config")
    validate(d)
    return to_cfg(d)


def to_cfg(d: dict) -> Cfg:
    return Cfg({k: (to_cfg(v) if isinstance(v, dict) else v) for k, v in d.items()})


def validate(d: dict):
    data, m = d["data"], d["model"]
    assert data["frames"] >= 1
    if data["past_only"]:
        assert data["retrieval_kind"] in ("t7", "none"), "past-only cannot read target-night pixels"
        assert d["experiment"]["history_regime"] == "past_only"
    assert data["retrieval_kind"] in ("resid", "raw", "resid_rawy", "t7", "none")
    assert data.get("radiance_norm", "fixed") in ("fixed", "city")
    if data.get("radiance_norm", "fixed") == "city":
        assert data.get("prior2", "none") == "none", "radiance_norm city: second prior not normalised"
        assert m.get("arch", "anchor") == "anchor", "radiance_norm city: anchor architecture only"
    assert m["e1"]["order"] in ("temporal_first", "spatial_first")
    assert m["e1"]["patch_embed"] in ("masked", "conv2ch")
    assert m["e1"].get("pos_embed", "learned") in ("learned", "sincos")
    if m["e1"].get("pos_embed", "learned") == "sincos":
        assert m["e1"]["dim"] % 4 == 0
    assert 224 % m["e1"]["patch_size"] == 0
    assert (224 // m["e1"]["patch_size"]) % m["e1"]["spatial_window"] == 0
    assert m["query"]["time_mode"] in ("concat", "film")
    assert data.get("prior", "p30") in ("p30", "aux_aef", "aux_osmpop", "aux_all", "aux_all_wx", "const", "last30")
    assert data.get("prior2", "none") in ("none", "p30")
    if data.get("prior2", "none") != "none":
        assert data["prior2"] != data.get("prior", "p30"), "prior2 must differ from the anchor prior"
        assert data["retrieval_kind"] in ("resid", "resid_rawy", "none"), "prior2 tokens defined for resid kinds only"
    if m["head"].get("dual_anchor", False):
        assert data.get("prior2", "none") != "none", "dual_anchor needs a second prior"
    assert m["head"].get("anchor", "p30") in ("p30", "none")
    if m["head"].get("anchor", "p30") == "none":
        assert not m["head"].get("dual_anchor", False), "direct head has no anchor to blend"
    if m["e2"]["enabled"]:
        assert data["e2_channels"], "E2 enabled but no channels"
    if m["e2"].get("dense_fusion", "none") != "none":
        assert m["e2"]["dense_fusion"] == "deform" and m["e2"]["enabled"]
        assert 56 in m["e2"]["pyramid"] and 224 // m["e1"]["patch_size"] == 56, "dense fusion aligns F1 with F2_56"
    if m["e2"]["global_latent"]:
        assert m["e2"]["enabled"] and m["e1"]["latent_count"] > 0
    if (m["e1"]["time_query"] or m["query"]["time_mode"] == "film") and not data["time_features"]:
        raise ValueError("time conditioning requested without time_features")
    assert m.get("arch", "anchor") in ("anchor", "senseiver")
    assert d["loss"].get("kind", "anchor") in ("anchor", "mse")
    if m.get("arch", "anchor") == "senseiver":     # target-night visible pixels only: nothing else may be built
        assert data["frames"] == 1 and not data["past_only"], "Senseiver reads the target night only"
        assert data["retrieval_kind"] == "none" and not m["e2"]["enabled"], "Senseiver has no retrieval / E2"
        assert not data["early_concat_channels"] and not data["time_features"] and not data["weather_features"]
        assert d["loss"].get("kind", "anchor") == "mse", "Senseiver is trained with its own MSE loss"


def _drop_late_defaults(dd: dict):
    """In place: remove LATE_DEFAULTS keys that sit at their default (absent == default)."""
    for path, v in LATE_DEFAULTS.items():
        sec = dd
        for p in path[:-1]:
            sec = sec.get(p, {})
        if path[-1] in sec and sec[path[-1]] == v:
            del sec[path[-1]]


def config_hash(d: dict) -> str:
    dd = copy.deepcopy(dict(d))
    dd["experiment"] = {k: v for k, v in dd["experiment"].items() if k not in DESCRIPTIVE}
    _drop_late_defaults(dd)
    blob = json.dumps(dd, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def continuation_compatible(src: dict, new: dict) -> list:
    """Differences between two resolved configs outside the descriptive fields and the
    continuation keys (must be empty for --init-from)."""
    def strip(d):
        dd = copy.deepcopy(dict(d))
        dd["experiment"] = {k: v for k, v in dd["experiment"].items() if k not in DESCRIPTIVE}
        dd["train"] = {k: v for k, v in dd["train"].items() if k not in CONTINUATION_KEYS}
        _drop_late_defaults(dd)
        return json.loads(json.dumps(dd, sort_keys=True, default=str))
    a, b = strip(src), strip(new)
    out = []
    def walk(x, y, where):
        for k in sorted(set(x) | set(y)):
            if isinstance(x.get(k), dict) and isinstance(y.get(k), dict):
                walk(x[k], y[k], f"{where}{k}.")
            elif x.get(k) != y.get(k):
                out.append(f"{where}{k}: {x.get(k)!r} -> {y.get(k)!r}")
    walk(a, b, "")
    return out


def dump(d: dict, path: Path):
    Path(path).write_text(yaml.safe_dump(json.loads(json.dumps(d)), sort_keys=False))
