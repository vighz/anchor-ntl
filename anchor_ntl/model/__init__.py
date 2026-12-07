"""ANCHOR, the retrieval dual-encoder Senseiver (see docs/legacy/ARCHITECTURE_B01.md).

    from anchor_ntl.model import load, AnchorInputs, predict
    model, provenance = load("checkpoints/anchor/seed0.pt", device="cuda:0")
"""
from anchor_ntl.model.anchor import Anchor, AnchorConfig  # noqa: F401
from anchor_ntl.model.checkpoint import load, save  # noqa: F401
from anchor_ntl.model.inputs import AnchorInputs, predict  # noqa: F401
