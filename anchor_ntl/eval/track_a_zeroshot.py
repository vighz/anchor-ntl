"""anchor_ntl/eval/track_a_zeroshot.py — TRACK A zero-shot scoring in any of the six cities.

Reuses fusion-prior-ablation-ntl's own scorer UNCHANGED (fp_scoring.score, score_run.build +
retr_eval.predict_fn_for, score_baselines.cmvit_predictor). Those modules read Columbus through
module-level functions; this file redirects exactly those functions, in-process, to the
requested city (nothing on disk in any sibling project is written or modified):

  columbus_data.load_field / frame_dates   -> data_products/fields/<city>/ (Columbus log1p+minmax
                                              normalisation = what the checkpoints were trained on)
  strict_priors.build_strict_stats        -> data_products/priors/<city>__columbus/
  priors.build_recent_stats / staleness    -> the strict bank / zeros (overwritten by the strict
                                              anchor; p_stale is zeroed by the model, date feature off)
  load_cmvit_split (dyn_loader, fp_scoring, score_baselines) -> frozen/track_a/split_<city>.json
  score_baselines.shipped_last30           -> the city's shipped Last_30_Clear_Average (x2, NASA-30)
  fp_scoring.CITY_MU                       -> the paper's city µ (only feeds NRMSE, not reported)

Standardisers, sigma_anom and the normaliser stay Columbus's: that is what zero-shot means.
The mask bank fp_scoring regenerates equals frozen/track_a/masks_test_<city>.npz (asserted).

    python -m anchor_ntl.eval.track_a_zeroshot build-fields --cities columbus phoenix ...   # local
    python -m anchor_ntl.eval.track_a_zeroshot score --city phoenix --method cmvit924 --gpu 0
    python -m anchor_ntl.eval.track_a_zeroshot score --city phoenix --method anchor --seed 0
    python -m anchor_ntl.eval.track_a_zeroshot verify-columbus --limit 5
methods: anchor (ANCHOR = p30_ep200__attention, --seed), cmvit924, cmvit924_citynorm,
         cmvit4999, nasa30, prior
"""
from __future__ import annotations

import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from anchor_ntl.config import FROZEN, PROJ, RESULTS, WORKSPACE

FP = WORKSPACE / "fusion-prior-ablation-ntl"
FIELDS = PROJ / "data_products" / "fields"
PRIORS = PROJ / "data_products" / "priors"
OUT = RESULTS / "track_a"
# ANCHOR = the user-designated main model (2026-10-19): simplified retrieval dual encoder
# (fusion-prior-ablation-ntl/configs/p30_ep200_retr32lin_simple__attention.yaml, FPSenseiver).
# The previous ANCHOR (p30_ep200__attention) is method "anchor200".
ANCHOR_RUN = "p30_ep200_retr32lin_simple__attention_seed{seed}"
ANCHOR200_RUN = "p30_ep200__attention_seed{seed}"
# global_mean / global_std from the released fine-tune checkpoints' args (CMVIT_CHECKPOINTS.md)
CMVIT_CITY_NORM = {"columbus": (7.006749153137207, 17.97350311279297),
                   "dfw": (24.203812, 34.133654), "paris": (14.213233, 24.198068),
                   "phoenix": (13.362702, 23.590179), "xian": (6.726979, 16.176773)}
for _p in (FP, WORKSPACE / "exogenous-prior-senseiver-ntl", WORKSPACE / "dual-encoder-senseiver-ntl",
           WORKSPACE / "conditional-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ── local: build the per-city field + x2 files (needs the GeoTIFFs) ────────────────────
def build_fields(cities):
    import rasterio
    from anchor_ntl.data.h5tiles import CITY_DIRS, NTL_ROOT
    from anchor_ntl.priors.strict_bank import columbus_meta, normalise, read_stack
    meta = columbus_meta()
    for c in cities:
        raw, dates = read_stack(c)
        data, mask = normalise(raw, meta)
        sp = json.loads((FROZEN / "track_a" / f"split_{c}.json").read_text())
        pos = {d: i for i, d in enumerate(dates)}
        idx = {k: [pos[d] for d in sp[k]] for k in ("train", "val", "test")}
        x2 = []
        for d in sp["test"]:
            f = (f"{NTL_ROOT}/{CITY_DIRS[c]}/{d[:4]}/Last_30_Clear_Average/"
                 f"VNP46A2_Last_30_Clear_Average_qflag_t{d.replace('-', '_')}.tif")
            with rasterio.open(f) as r:
                x2.append(r.read(1).astype(np.float32))
        x2 = np.stack(x2)
        assert np.isfinite(x2).all()
        # paper normalisation stats for the CMViT city-norm variant (p.16 rule, train window)
        lo, hi = sp["windows"]["train"]
        sel = [i for i, d in enumerate(dates) if lo <= d <= hi and np.isnan(raw[i]).mean() < 0.80]
        v = np.concatenate([raw[i][np.isfinite(raw[i])] for i in sel]).astype(np.float64)
        out = FIELDS / c
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "data.npy", data)
        np.save(out / "mask.npy", mask)
        np.save(out / "year.npy", np.array([int(d[:4]) for d in dates], np.int32))
        np.save(out / "last30_test.npy", x2)
        (out / "frame_dates.txt").write_text("\n".join(dates) + "\n")
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        (out / "split_idx.json").write_text(json.dumps(
            {k: dict(idx=v, n=len(v), first=sp[k][0], last=sp[k][-1]) for k, v in idx.items()}))
        (out / "city_norm.json").write_text(json.dumps(dict(
            mean=float(v.mean()), std=float(v.std()), n_scenes=len(sel),
            rule="finite radiance, train-window scenes with < 80 % missing (manuscript p.16)")))
        print(c, data.shape, f"test {len(idx['test'])}", f"city mean/std {v.mean():.4f}/{v.std():.4f}",
              flush=True)


# ── redirection ──────────────────────────────────────────────────────────────────────
def install_city(city, mu=None):
    import paths  # noqa: F401  dual-encoder-senseiver-ntl/paths.py wires columbus_ntl etc.
    import columbus_data
    import priors
    import strict_priors
    import dyn_loader
    import fp_scoring
    fd = FIELDS / city
    field = dict(data=np.load(fd / "data.npy"), mask=np.load(fd / "mask.npy"),
                 year=np.load(fd / "year.npy"), meta=json.loads((fd / "meta.json").read_text()))
    dates = np.array((fd / "frame_dates.txt").read_text().split())
    pdir = PRIORS / f"{city}__columbus"
    pm = np.load(pdir / "p_mean30_strict.npy")
    ps = np.load(pdir / "p_std30_strict.npy")
    tier = np.load(pdir / "fallback_tier30_strict.npy")
    assert list(dates) == (pdir / "frame_dates.txt").read_text().split()
    sp = json.loads((fd / "split_idx.json").read_text())
    split = tuple(np.asarray(sp[k]["idx"], np.int64) for k in ("train", "val", "test"))
    x2 = np.load(fd / "last30_test.npy")

    columbus_data.load_field = lambda rebuild=False: field
    _orig_split = columbus_data.split_indices

    def split_indices_city(year, split_mode="year", n_train=None):
        """paper_year logic verbatim minus its Columbus-only figure-date assertion
        (2024-08-17 must be in test); the result is replaced by the track-A split anyway."""
        if split_mode != "paper_year":
            return _orig_split(year, split_mode, n_train)
        year = np.asarray(year)
        keep = columbus_data.percent_masked() <= columbus_data.PAPER_YEAR_MASK_PCT
        tr = np.where((year <= columbus_data.PAPER_YEAR_TRAIN_END) & keep)[0]
        te = np.where((year == columbus_data.PAPER_YEAR_TRAIN_END + 1) & keep)[0]
        return tr, te
    if city != "columbus":
        columbus_data.split_indices = split_indices_city
    columbus_data.frame_dates = lambda: dates
    strict_priors.build_strict_stats = lambda *a, **k: (pm, ps, tier)
    priors.build_recent_stats = lambda *a, **k: (pm, ps)
    priors.build_staleness = lambda *a, **k: np.zeros(pm.shape, np.float32)
    for mod in (dyn_loader, fp_scoring):
        mod.load_cmvit_split = lambda: split
    fp_scoring._BANK = None
    if mu is not None:
        fp_scoring.CITY_MU = float(mu)
    try:
        import score_baselines
        score_baselines.load_cmvit_split = lambda: split
        score_baselines.shipped_last30 = lambda: {int(t): x2[i].reshape(-1)
                                                  for i, t in enumerate(split[2])}
    except Exception:
        pass
    return field, dates, split


def check_bank_equals_frozen(city):
    """fp_scoring's regenerated masks == the frozen track-A masks (every instance)."""
    import fp_scoring
    z = np.load(FROZEN / "track_a" / f"masks_test_{city}.npz")
    packed = z["masked_patch_packed"]
    j = 0
    for t, d, avail, truth, ms in fp_scoring.bank():
        for k, seed, is_s in ms:
            assert str(z["date"][j]) == d and int(z["seed"][j]) == seed
            mp = np.unpackbits(packed[j])[:112 * 112].reshape(112, 112).astype(bool)
            pix = np.repeat(np.repeat(mp, 2, 0), 2, 1).reshape(-1)
            assert np.array_equal(~pix[avail], is_s), (d, seed)
            j += 1
    assert j == len(z["date"])
    return j


def score(city, method, seed, gpu, runs_dir, limit=None, out=None):
    import torch
    torch.set_num_threads(int(os.environ.get("TA_TORCH_THREADS", "1")))  # per-mask conv is
    # ~86x slower multi-threaded on an oversubscribed node (fp_scoring.bank's own note)
    paper_mu = json.loads((FROZEN / "track_a" / "MANIFEST.json").read_text())["summary"]["paper_city_mu"]
    install_city(city, mu=paper_mu[city])
    import fp_scoring
    n_checked = check_bank_equals_frozen(city)
    if limit:
        fp_scoring._BANK = fp_scoring.bank()[:limit]
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    out = Path(out or OUT / city)
    out.mkdir(parents=True, exist_ok=True)
    tag = (f"anchor_seed{seed}" if method == "anchor" else
           f"anchor200_seed{seed}" if method == "anchor200" else
           f"{method}_seed{seed}" if method.startswith("anchor_") else method)
    csv_path = out / f"metrics_{tag}{'_limit' + str(limit) if limit else ''}.csv"
    if method in ("anchor", "anchor200"):
        import score_run
        run = (ANCHOR_RUN if method == "anchor" else ANCHOR200_RUN).format(seed=seed)
        model, loader = score_run.build(score_run.best_ckpt(run, "loss", Path(runs_dir)), device)
        fn = score_run.predict_fn_for(model, loader, device)
        fp_scoring.score(lambda t, s, q, sd: fn(t, s, q), csv_path)
    elif method in ("cmvit924", "cmvit924_citynorm", "cmvit4999"):
        import score_baselines
        if method == "cmvit924_citynorm":
            if city in CMVIT_CITY_NORM:          # CMViT's own city stats (fine-tune ckpt args)
                score_baselines.MEAN, score_baselines.STD = CMVIT_CITY_NORM[city]
            else:                                # Cairo: no ckpt -> p.16 rule, train window
                cn = json.loads((FIELDS / city / "city_norm.json").read_text())
                score_baselines.MEAN, score_baselines.STD = cn["mean"], cn["std"]
        ck = score_baselines.CKPTS["cmvit_ckpt4999" if method == "cmvit4999" else "cmvit_ckpt924"]
        fp_scoring.score(score_baselines.cmvit_predictor(ck, device), csv_path, radiance_out=True)
    elif method == "nasa30":
        import score_baselines
        x2 = score_baselines.shipped_last30()
        fp_scoring.score(lambda t, s, q, sd: x2[t][q], csv_path, radiance_out=True)
    elif method == "prior":
        import strict_priors
        pm, _, _ = strict_priors.build_strict_stats()
        flat = pm.reshape(pm.shape[0], -1)
        fp_scoring.score(lambda t, s, q, sd: flat[t][q], csv_path)
    else:
        extra_methods(city, method, seed, device, runs_dir, csv_path)
    rows = list(csv.DictReader(open(csv_path)))
    med = {k: float(np.median([float(r[k]) for r in rows])) for k in ("R2_COD", "RMSE", "MAE", "Bias", "R2")}
    print(f"[track_a] {city} {tag}: n={len(rows)} (bank checked {n_checked}) "
          + " ".join(f"{k}={v:.4f}" for k, v in med.items()), flush=True)
    return csv_path



# ── variants / inference-only tests (2026-10-14) ──────────────────────────────────────
DIST_REF = FROZEN / "dist_match_ref.json"
SELFCAL_FRAC, SELFCAL_MIN = 0.30, 200


def build_anchor_variant(ckpt, device):
    """score_run.build with the variant classes (asserts the same loader/ckpt contract)."""
    from exo_eval import exo_loader_cfg
    from anchor_ntl.methods import anchor_variants as AV
    model = AV.variant_model_class().load_from_checkpoint(str(ckpt), map_location="cpu")
    model = model.eval().to(device)
    h = model.hparams
    cfg = exo_loader_cfg(h)
    cfg["dyn_channels"] = list(getattr(h, "dyn_channels", []) or [])
    cfg["protocol"] = str(getattr(h, "protocol", "legacy_2024"))
    cfg["anchor_variant"] = str(getattr(h, "anchor_variant", "none"))
    loader = AV.variant_loader_class()(cfg)
    assert abs(float(loader.sigma_anom) - float(h.sigma_anom)) < 1e-6, "sigma_anom mismatch"
    assert model.fusion_mode == str(h.fusion)
    return model, loader


def _retransform(city, a, b):
    """Swap the installed city arrays for their affinely transformed versions."""
    import columbus_data
    import priors
    import strict_priors
    from anchor_ntl.methods import anchor_variants as AV
    field = columbus_data.load_field()
    pm, ps, tier = strict_priors.build_strict_stats()
    f2, pm2, ps2 = AV.apply_affine(field, pm, ps, a, b)
    columbus_data.load_field = lambda rebuild=False: f2
    strict_priors.build_strict_stats = lambda *x, **k: (pm2, ps2, tier)
    priors.build_recent_stats = lambda *x, **k: (pm2, ps2)
    return field, pm


def dist_match_ref():
    if DIST_REF.exists():
        return json.loads(DIST_REF.read_text())
    from anchor_ntl.methods import anchor_variants as AV
    fd = FIELDS / "columbus"
    field = dict(data=np.load(fd / "data.npy", mmap_mode="r"), mask=np.load(fd / "mask.npy", mmap_mode="r"))
    tr = np.asarray(json.loads((fd / "split_idx.json").read_text())["train"]["idx"])
    _, _, st = AV.city_affine(field, np.zeros((1, 1, 1)), tr, dict(mu=0.0, sd=1.0))
    DIST_REF.write_text(json.dumps(dict(st, definition="Columbus finite train-window pixels, "
                                        "log1p+minmax space, every ~len/400-th train night"), indent=2))
    return st


def _vis_patch(s_idx, H=224, W=224, p=2):
    g = np.zeros(H * W, bool); g[s_idx] = True
    return g.reshape(H // p, p, W // p, p).all(axis=(1, 3))


def selfcal(free_fn, truth_r):
    """Test-time self-calibration from the scene's OWN observed pixels: hide a cloud-shaped
    30 % of the visible patches (CMViT's generator, seed + 100000), predict them from the rest,
    fit log1p(y) = a + b log1p(yhat) by least squares, apply to the real gap prediction.
    free_fn(t, s_idx, q_idx) -> radiance. truth_r(t, idx) -> observed radiance (an input)."""
    from cmvit_mask import cmvit_masked_patch
    log = []

    def fn(t, s_idx, q_idx, seed):
        vis = _vis_patch(s_idx)
        L, nv = vis.size, int(vis.sum())
        ratio = (L - nv + SELFCAL_FRAC * nv) / L
        cal = cmvit_masked_patch(~vis, ratio, int(seed) + 100000, 11).reshape(vis.shape) & vis
        pix = np.repeat(np.repeat(cal, 2, 0), 2, 1).reshape(-1)
        s_cal, q_cal = s_idx[~pix[s_idx]], s_idx[pix[s_idx]]
        a, b = 0.0, 1.0
        if q_cal.size >= SELFCAL_MIN and s_cal.size >= 50:
            pc = np.log1p(np.clip(free_fn(t, s_cal, q_cal), 0, None))
            yc = np.log1p(np.clip(truth_r(t, q_cal), 0, None))
            A = np.stack([np.ones_like(pc), pc], 1)
            a, b = np.linalg.lstsq(A, yc, rcond=None)[0]
            b = float(np.clip(b, 0.25, 4.0))
            a = float(yc.mean() - b * pc.mean())
        log.append((t, int(seed), int(q_cal.size), a, b))
        p = free_fn(t, s_idx, q_idx)
        return np.expm1(a + b * np.log1p(np.clip(p, 0, None))).astype(np.float32)
    fn.log = log
    return fn


def cmvit_free_fn(ckpt, device):
    """CMViT forward with the patch mask implied by the sensor set (any s/q split)."""
    import torch
    import columbus_data
    import eval_cmvit
    import score_baselines as SB
    import models_CMViT_multi_input_v1 as M
    model = M.CMViT_NTL()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval().to(device)
    model.simulated_cloud_masking = eval_cmvit._forced_masking_factory(model)
    f = columbus_data.load_field()
    data, mask, meta = f["data"], f["mask"], f["meta"]
    x2 = SB.shipped_last30()

    @torch.no_grad()
    def fn(t, s_idx, q_idx):
        mp = ~_vis_patch(s_idx)
        model._forced_patch_mask = torch.from_numpy(mp.reshape(1, -1)).to(device)
        x1 = columbus_data.norm_to_radiance(np.asarray(data[t]), meta).astype(np.float32).reshape(-1).copy()
        x1[~np.asarray(mask[t]).reshape(-1)] = np.nan
        imgs = np.stack([(x1 - SB.MEAN) / SB.STD, (x2[t] - SB.MEAN) / SB.STD]).reshape(1, 2, 224, 224)
        _, pred, _ = model(torch.from_numpy(imgs).float().to(device), 0.75, seed=0)
        return (model.unpatchify(pred)[0, 0].cpu().numpy().reshape(-1) * SB.STD + SB.MEAN)[q_idx]
    return fn


def extra_methods(city, method, seed, device, runs_dir, csv_path):
    """anchor_scene_norm | anchor_pp_scale | anchor_distmatch | anchor_selfcal | cmvit924_selfcal"""
    import columbus_data
    import fp_scoring
    from anchor_ntl.methods import anchor_variants as AV
    meta = columbus_data.load_field()["meta"]
    rad = lambda x: columbus_data.norm_to_radiance(np.asarray(x, np.float64), meta).astype(np.float32)
    field0 = columbus_data.load_field()
    truth_r = lambda t, idx: rad(np.asarray(field0["data"][t]).reshape(-1)[idx])
    if method in ("cmvit924_selfcal", "cmvit924_citynorm_selfcal"):
        import score_baselines as SB
        if method == "cmvit924_citynorm_selfcal":
            if city in CMVIT_CITY_NORM:
                SB.MEAN, SB.STD = CMVIT_CITY_NORM[city]
            else:
                cn = json.loads((FIELDS / city / "city_norm.json").read_text())
                SB.MEAN, SB.STD = cn["mean"], cn["std"]
        fn = selfcal(cmvit_free_fn(SB.CKPTS["cmvit_ckpt924"], device), truth_r)
    elif method in ("anchor_scene_norm", "anchor_pp_scale"):
        import de_loader
        v = method.replace("anchor_", "")
        a = b = None
        if v == "scene_norm":
            import strict_priors
            consts = json.loads(AV.SCENE_CONST.read_text())
            a, b = AV.scene_affine(strict_priors.build_strict_stats()[0], consts)
            _retransform(city, a, b)
            de_loader.DATA = AV.VARIANT_STD / "scene_norm"
        ck = sorted((Path(runs_dir) / f"anchor_{v}_seed{seed}" / "version_0" / "checkpoints").glob("best-epoch=*.ckpt"))
        assert len(ck) == 1, ck
        model, loader = build_anchor_variant(ck[0], device)
        from retr_eval import predict_fn_for
        base = predict_fn_for(model, loader, device)
        fn = ((lambda t, s, q, sd: rad(AV.invert(base(t, s, q), t, a, b))) if v == "scene_norm"
              else (lambda t, s, q, sd: rad(base(t, s, q))))
    elif method in ("anchor_distmatch", "anchor_selfcal"):
        import score_run
        score_run.RUNS = Path(runs_dir)
        a = b = None
        if method == "anchor_distmatch":
            import strict_priors
            pm = strict_priors.build_strict_stats()[0]
            tr = np.asarray(json.loads((FIELDS / city / "split_idx.json").read_text())["train"]["idx"])
            a, b, st = AV.city_affine(field0, pm, tr, dist_match_ref())
            print(f"[dist_match] {city}: mu/sd {st} -> Columbus {dist_match_ref()}", flush=True)
            _retransform(city, a, b)
        model, loader = score_run.build(score_run.best_ckpt(ANCHOR_RUN.format(seed=seed), "loss", Path(runs_dir)), device)
        base = score_run.predict_fn_for(model, loader, device)
        if method == "anchor_distmatch":
            fn = lambda t, s, q, sd: rad(AV.invert(base(t, s, q), t, a, b))
        else:
            fn = selfcal(lambda t, s, q: rad(base(t, s, q)), truth_r)
    else:
        raise ValueError(method)
    fp_scoring.score(fn, csv_path, radiance_out=True)
    if hasattr(fn, "log"):
        bs = np.array([r[4] for r in fn.log]); n = np.array([r[2] for r in fn.log])
        Path(str(csv_path).replace(".csv", "_selfcal.json")).write_text(json.dumps(dict(
            n=len(bs), b_median=float(np.median(bs)), b_p10_p90=[float(np.percentile(bs, 10)), float(np.percentile(bs, 90))],
            n_cal_median=float(np.median(n)), identity_fallbacks=int((n < SELFCAL_MIN).sum()))))

def verify_columbus(limit, gpu, runs_dir):
    """Columbus through the redirected path must reproduce the banked cmvit_pub CSVs."""
    ref = FP / "results" / "test"
    pairs = [("cmvit924", "metrics_cmvit_ckpt924.csv", None),
             ("nasa30", "metrics_nasa30.csv", None),
             ("anchor", "metrics_p30_ep200_retr32lin_simple__attention_seed0.csv", 0)]
    res = {}
    for method, refname, seed in pairs:
        p = score("columbus", method, seed or 0, gpu, runs_dir, limit=limit,
                  out=OUT / "verify_columbus")
        a = list(csv.DictReader(open(p)))
        b = list(csv.DictReader(open(ref / refname)))[:len(a)]
        d = max(abs(float(x[k]) - float(y[k])) for x, y in zip(a, b)
                for k in ("R2_COD", "RMSE", "MAE", "Bias"))
        assert all(x["date"] == y["date"] and x["seed"] == y["seed"] for x, y in zip(a, b))
        res[method] = dict(n=len(a), max_abs_diff=d)
        print(method, res[method], flush=True)
    (OUT / "verify_columbus" / "VERIFY.json").write_text(json.dumps(res, indent=2))
    assert all(v["max_abs_diff"] < 1e-4 for v in res.values()), res
    print("COLUMBUS REPRODUCED THROUGH THE CITY PATH", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-fields", "score", "verify-columbus"])
    ap.add_argument("--cities", nargs="*", default=[])
    ap.add_argument("--city")
    ap.add_argument("--method")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--runs", default=str(FP / "runs_osc"))
    a = ap.parse_args()
    if a.cmd == "build-fields":
        build_fields(a.cities)
    elif a.cmd == "score":
        score(a.city, a.method, a.seed, a.gpu, a.runs, a.limit)
    else:
        verify_columbus(a.limit, a.gpu, a.runs)
