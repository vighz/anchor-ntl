"""anchor_ntl/model/convert.py — bring trained checkpoints into this repo.

Reads the original Lightning checkpoints (written by fusion-prior-ablation-ntl on OSC and
pulled to its runs_osc/), converts each to the clean format, and writes

    checkpoints/<name>/seed<k>.pt              clean checkpoint (load with model.checkpoint.load)
    checkpoints/<name>/legacy/seed<k>.ckpt     the untouched original, for provenance
    checkpoints/<name>/MANIFEST.json           sources, epochs, sha256 of every file

<name> is ``anchor`` or a tested variant (``variants/<config name>``). Each converted
variant's configuration is checked against configs/variants/<config name>.yaml. Variants
whose original run kept the helper statistics live (direct_head, no_linear_loss,
no_retrieval) cannot be converted exactly and are not listed. The source folders are only read.

    python -m anchor_ntl.model.convert                  # ANCHOR
    python -m anchor_ntl.model.convert --variants       # + every convertible variant
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil

from anchor_ntl.config import PROJ, WORKSPACE
from anchor_ntl.model.checkpoint import convert_lightning, save

SRC = WORKSPACE / "fusion-prior-ablation-ntl" / "runs_osc"
FP_STD = WORKSPACE / "dual-encoder-senseiver-ntl" / "data" / "prior_feat_std_strict.json"
CKPTS = PROJ / "checkpoints"

# name -> (original run name, seeds, variant config or None for ANCHOR)
MODELS = {
    "anchor": ("p30_ep200_retr32lin_simple__attention", (0, 1, 2), None),
    "variants/no_prior_features": ("p30_ep200_retr32lin_simple_nofp__attention", (0, 1, 2),
                                   "no_prior_features"),
    "variants/prior_features_in_e2": ("p30_ep200_retr32lin_simple_fpE2__attention", (0, 1, 2),
                                      "prior_features_in_e2"),
    "variants/e2_blanking": ("p30_ep200_retr32lin_nostats__attention", (0, 1, 2), "e2_blanking"),
    "variants/k8": ("p30_ep200_retr8lin_simple__attention", (0,), "k8"),
    "variants/k16": ("p30_ep200_retr16lin_simple__attention", (0,), "k16"),
    "variants/k64": ("p30_ep200_retr64lin_simple__attention", (0,), "k64"),
}


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(name):
    run, seeds, variant = MODELS[name]
    out = CKPTS / name
    (out / "legacy").mkdir(parents=True, exist_ok=True)
    cfg_file = PROJ / "configs" / ("anchor.yaml" if variant is None else f"variants/{variant}.yaml")
    from anchor_ntl.train.anchor_train import load_config
    expected = load_config(cfg_file)[0].to_dict()
    manifest = {"model": name, "config": str(cfg_file.relative_to(PROJ)),
                "original_run": f"fusion-prior-ablation-ntl/runs_osc/{run}_seed<k>",
                "fp_standardiser_source": str(FP_STD.relative_to(WORKSPACE)), "seeds": {}}
    for s in seeds:
        found = sorted((SRC / f"{run}_seed{s}" / "version_0" / "checkpoints").glob("best-epoch=*.ckpt"))
        assert len(found) == 1, found
        model, prov = convert_lightning(found[0], FP_STD)
        got = model.cfg.to_dict()
        diff = {k: (got[k], expected[k]) for k in got if got[k] != expected[k]}
        assert not diff, f"{name} seed {s}: checkpoint config differs from {cfg_file.name}: {diff}"
        prov["source"] = str(found[0].relative_to(WORKSPACE))
        clean, legacy = out / f"seed{s}.pt", out / "legacy" / f"seed{s}.ckpt"
        save(model, clean, prov)
        shutil.copy2(found[0], legacy)
        manifest["seeds"][str(s)] = {"epoch": prov["epoch"], "source": prov["source"],
                                     "clean": clean.name, "clean_sha256": sha256(clean),
                                     "legacy": f"legacy/{legacy.name}",
                                     "legacy_sha256": sha256(legacy), "n_params": model.n_params}
        print(f"[convert] {name} seed {s}: epoch {prov['epoch']} -> {clean.relative_to(PROJ)} "
              f"({model.n_params} params, config == {cfg_file.name})")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", action="store_true", help="also convert the tested variants")
    a = ap.parse_args()
    for name in MODELS:
        if name == "anchor" or a.variants:
            convert(name)


if __name__ == "__main__":
    main()
