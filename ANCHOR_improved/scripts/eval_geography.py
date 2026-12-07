#!/usr/bin/env python
"""eval_geography.py — held-out geography (F03): score a Columbus-trained run zero-shot on the
other five track-A cities (CMViT's own protocol and frozen masks per city), exactly as the
established framework scores the published ANCHOR outside Columbus (Columbus normalisation and
feature standardisation; each city's own strict P30 bank built with Columbus constants).

Only models whose inputs exist for every city can be scored: radiance history, P30 and its
as-of history channels (scripts/make_p30_asof.py --city <c>), calendar time. Static geography
(OSM / GHSL / AlphaEarth) and weather are built for Columbus only -> such runs are refused.

    python ANCHOR_improved/scripts/eval_geography.py --run-dir ANCHOR_improved/runs/F01_seed42_full --device cuda:0

--norm city follows CMViT's zero-shot protocol (manuscript Sec. 3.2 / Table 4: inputs standardised
with each city's own training-set statistics): the feature standardisation (P30 z-score and the E2
channel stats) is refitted on the target city's train split, the weights stay Columbus-trained.
The radiance transform itself (log1p + fixed min-max) is a constant, identical for every city.
Outputs go to <run>/geography/<city>/ (columbus norm) or <run>/geography_citynorm/<city>/.

Release note: like scripts/evaluate.py, this writes into --run-dir. For a released checkpoint
use scripts/score_checkpoint.py --geography [--norm city].
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from anchor_improved import config as C  # noqa: E402

CITIES = ("phoenix", "dfw", "cairo", "paris", "xian")
# last30 = the city's own shipped CMViT composite (scripts/build_last30_prior.py --city <c>; ANCHOR_composite)
PORTABLE = {"p30", "p_std30", "p30_mad", "p30_age", "p30_span", "p30_count", "p30_qfrac", "last30"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cities", default=",".join(CITIES))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--norm", choices=("columbus", "city"), default="columbus")
    a = ap.parse_args()
    import torch
    from anchor_improved.data.batches import SceneBuilder
    from anchor_improved.data.features import expand
    from anchor_improved.data.store import CityData
    from anchor_improved.evaluation.evaluate import model_predictor, score
    from anchor_improved.training.trainer import build
    run = Path(a.run_dir)
    cfg = C.to_cfg(C._read(run / "config_resolved.yaml"))
    need = set(expand(cfg.data.e2_channels) + expand(cfg.data.early_concat_channels))
    if need - PORTABLE or cfg.data.weather_features:
        sys.exit(f"refused: inputs not built outside Columbus: {sorted(need - PORTABLE)} {cfg.data.weather_features}")
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    out = {}
    for city in a.cities.split(","):
        cd = CityData(city)
        cfg["data"]["city"] = city
        stats = ck["feature_stats"] if a.norm == "columbus" else None   # None -> fit on the city's train split
        _, _, model = build(cfg, stats, city=cd)
        model.load_state_dict(ck["model"])
        model.to(a.device)
        builder = SceneBuilder(cd, cfg, stats)
        od = run / ("geography" if a.norm == "columbus" else "geography_citynorm") / city
        s = score(model_predictor(model, builder, a.device), cd, "test", od, limit_scenes=a.limit)
        out[city] = {"median": s["median"], "pooled": s["pooled"], "n_cases": s["n_cases"], "norm": a.norm,
                     "feature_stats": builder.stats()}
        (od / "summary.json").write_text(json.dumps(out[city], indent=2, default=float))


if __name__ == "__main__":
    main()
