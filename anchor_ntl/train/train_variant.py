"""anchor_ntl/train/train_variant.py — train an ANCHOR variant on Columbus (OSC).

fusion-prior-ablation-ntl/train_fp.py is loaded READ-ONLY by file path and run unchanged
except for three module-level swaps: DynLoader -> VariantDynLoader, RetrievalSenseiver ->
AnchorVariantSenseiver, RUNS -> anchor-ntl/runs/variants. For scene_norm the Columbus data
sources are redirected to their scene-normalised versions first (anchor_variants.py).
Same config as ANCHOR (configs/p30_ep200__attention.yaml): 200 epochs, attention fusion,
min-val-loss checkpoint, cmvit_pub split (train <= 2023-03-11).

    python -m anchor_ntl.train.train_variant --variant pp_scale --seed 0 --gpu_device 0
    python -m anchor_ntl.train.train_variant --variant scene_norm --seed 0 --smoke
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import argparse
import importlib.util as ilu

from anchor_ntl.config import RUNS, WORKSPACE
from anchor_ntl.methods import anchor_variants as AV

FP = WORKSPACE / "fusion-prior-ablation-ntl"
CONFIG = FP / "configs" / "p30_ep200__attention.yaml"
OUT = RUNS / "variants"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["scene_norm", "pp_scale"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_device", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.variant == "scene_norm":
        AV.install_scene_norm_columbus_training()
    spec = ilu.spec_from_file_location("_frozen_train_fp", FP / "train_fp.py")
    tf = ilu.module_from_spec(spec)
    spec.loader.exec_module(tf)
    Loader, Model = AV.variant_loader_class(), AV.variant_model_class()
    tf.DynLoader, tf.RetrievalSenseiver, tf.RUNS = Loader, Model, OUT

    _orig_build = tf.build_configs                       # inject the variant tag into data_config

    def build_configs(cfg):
        d, e, dec = _orig_build(cfg)
        d["anchor_variant"] = a.variant
        return d, e, dec
    tf.build_configs = build_configs

    argv = ["train_fp.py", "--config", str(CONFIG), "--seed", str(a.seed),
            "--run_name", f"anchor_{a.variant}_seed{a.seed}", "--num_workers", str(a.num_workers)]
    if a.gpu_device is not None:
        argv += ["--gpu_device", str(a.gpu_device)]
    if a.max_epochs:
        argv += ["--max_epochs", str(a.max_epochs)]
    if a.smoke:
        argv += ["--smoke"]
    sys.argv = argv
    tf.main()


if __name__ == "__main__":
    main()
