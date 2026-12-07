"""Phase 2 unit tests for anchor_ntl/eval/metrics.py and strata.py.

(1) Re-scores the BANKED T0 Columbus predictions (temporal-senseiver results/preds/
    t0_baseline_seed{s}.npy, the legacy 176 x 30 seed-33 protocol) with the new metric code:
    per-instance R2_PEARSON / MAE / BIAS / NRMSE_MU must equal the banked per-instance CSVs,
    and the 5-seed mean of medians must reproduce 0.851 (0.85100 +/- 0.00022).
    These are already-banked predictions; no model is run and no new test set is touched.
    Needs the training workspace beside this repository; skipped (with the reason) without it.
(2) Closed-form checks of both R2 definitions, SSIM/MS-SSIM identities, CRPS, and the
    strata helpers against brute force.

    python -m tests.test_metrics
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date, timedelta

import numpy as np

from anchor_ntl.config import READONLY, RESULTS
from anchor_ntl.eval import metrics as M
from anchor_ntl.eval import strata as S

PREDS = READONLY["temporal"] / "results" / "preds"
BANKED = READONLY["temporal"] / "results"
COLUMBUS_MU_HARNESS = 7.006749153137207       # the harness's NRMSE_mu normaliser (Columbus)


def _skip(reason: str) -> None:
    """Skip the calling test: pytest.skip under pytest, a printed SKIPPED line under python -m."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"SKIPPED: {reason}")


def _meta():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(READONLY["columbus_ntl"]))
    import columbus_data                                        # read-only import
    return columbus_data.load_field()["meta"]


def test_banked_t0(seeds=(0, 1, 2, 3, 4)):
    # (1) needs the training workspace next to this repository: the columbus_data module and the
    # banked T0 predictions. A clone of this repository has neither, so (1) is skipped there.
    if not (READONLY["columbus_ntl"] / "columbus_data.py").is_file():
        return _skip("test_banked_t0 needs the workspace module columbus_data "
                     f"({READONLY['columbus_ntl'] / 'columbus_data.py'}), absent in a clone")
    if not (PREDS / "index.npz").is_file():
        return _skip(f"test_banked_t0 needs the banked T0 predictions ({PREDS}), absent in a clone")
    meta = _meta()
    lmin, lmax = meta["log_lmin"], meta["log_lmax"]
    idx = dict(np.load(PREDS / "index.npz"))
    gt_all = np.load(PREDS / "keys.npz")["gt_r"]               # materialise once
    starts, ns = idx["start"], idx["n"]
    out = {}
    for s in seeds:
        pred_n = np.load(PREDS / f"t0_baseline_seed{s}.npy", mmap_mode="r")
        rows = list(csv.DictReader(open(BANKED / f"metrics_t0_baseline_seed{s}.csv")))
        assert len(rows) == len(starts) == 5280
        r2p, r2c, worst = [], [], dict(R2_PEARSON=0.0, MAE=0.0, BIAS=0.0, NRMSE_MU=0.0)
        for j, r in enumerate(rows):
            a, n = int(starts[j]), int(ns[j])
            pr = np.expm1(np.asarray(pred_n[a:a + n], np.float64) * (lmax - lmin) + lmin)
            gt = gt_all[a:a + n].astype(np.float64)
            ok = np.isfinite(pr) & np.isfinite(gt)
            m = M.point_metrics(gt[ok], pr[ok], mu=COLUMBUS_MU_HARNESS, iqr=1.0)
            for k, bk in (("R2_PEARSON", "R2"), ("MAE", "MAE"), ("BIAS", "Bias"),
                          ("NRMSE_MU", "NRMSE_mu")):
                worst[k] = max(worst[k], abs(m[k] - float(r[bk])))
            r2p.append(m["R2_PEARSON"]); r2c.append(m["R2_COD"])
        out[s] = dict(median_R2_PEARSON=float(np.median(r2p)),
                      median_R2_COD=float(np.median(r2c)),
                      banked_median_R2=float(np.median([float(r["R2"]) for r in rows])),
                      max_abs_diff_vs_banked=worst)
        print(f"seed {s}: {json.dumps(out[s])}", flush=True)
        for k, v in worst.items():
            assert v < 1e-4, f"seed {s} {k} differs from banked CSV by {v:.2e}"
    meds = np.array([out[s]["median_R2_PEARSON"] for s in seeds])
    cods = np.array([out[s]["median_R2_COD"] for s in seeds])
    summ = dict(seeds=list(seeds), R2_PEARSON_mean_of_medians=float(meds.mean()),
                R2_PEARSON_sd=float(meds.std(ddof=1)), R2_COD_mean_of_medians=float(cods.mean()),
                R2_COD_sd=float(cods.std(ddof=1)), per_seed=out)
    print("5-seed:", json.dumps({k: v for k, v in summ.items() if k != "per_seed"}))
    assert abs(meds.mean() - 0.85100) < 5e-5, meds.mean()
    assert round(float(meds.mean()), 3) == 0.851
    (RESULTS / "metrics_unit_test_banked_t0.json").write_text(json.dumps(summ, indent=2))
    return summ


def test_closed_form():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 3.0, 5000)
    assert abs(M.r2_pearson(y, y) - 1) < 1e-12 and abs(M.r2_cod(y, y) - 1) < 1e-12
    yh = 2.0 * y + 5.0                                     # affine: Pearson 1, COD << 1
    assert abs(M.r2_pearson(y, yh) - 1) < 1e-12 and M.r2_cod(y, yh) < 0
    assert abs(M.r2_cod(y, np.full_like(y, y.mean()))) < 1e-12
    yh = y + rng.normal(0, 1, y.size)
    ref = 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    assert abs(M.r2_cod(y, yh) - ref) < 1e-12
    assert abs(M.r2_pearson(y, yh) - np.corrcoef(y, yh)[0, 1] ** 2) < 1e-12
    pm = M.point_metrics(y, y + 1.0, mu=2.0, iqr=4.0, tail_edges=(np.quantile(y, .9), np.quantile(y, .99)))
    assert abs(pm["BIAS"] - 1) < 1e-12 and abs(pm["MAE"] - 1) < 1e-12 and abs(pm["RMSE"] - 1) < 1e-12
    assert abs(pm["NRMSE_MU"] - 0.5) < 1e-12 and abs(pm["NRMSE_IQR"] - 0.25) < 1e-12
    img = rng.random((224, 224))
    assert abs(M.ssim(img, img) - 1) < 1e-12 and abs(M.ms_ssim(img, img) - 1) < 1e-9
    assert M.ssim(img, rng.random((224, 224))) < 0.2
    assert abs(M.power_spectrum_ratio(img, img) - 1) < 1e-9 and M.sobel_rmse(img, img) == 0
    sm = M.power_spectrum_ratio(M._gauss_win(img, 2.0), img)
    assert sm < 0.5, sm                                      # smoothing loses texture
    # CRPS: Gaussian closed form vs a large ensemble
    mu, sd = rng.normal(0, 1, 200), np.full(200, 1.3)
    yy = rng.normal(0, 1, 200)
    ens = rng.normal(mu[None], sd[None], (4000, 200))
    assert abs(M.crps_gaussian(yy, mu, sd) - M.crps_ensemble(yy, ens)) < 0.01
    print("closed-form metric checks PASS")


def test_strata():
    rng = np.random.default_rng(1)
    T, P = 60, 300
    hist = rng.random((T, P)) < 0.3
    d0 = date(2023, 1, 1)
    dates = [(d0 + timedelta(days=int(k))).isoformat()
             for k in np.sort(rng.choice(120, T, replace=False))]
    for t in (0, 1, 17, 59):
        got = S.staleness_days(hist, dates, t)
        for p in range(P):
            prev = [i for i in range(t) if hist[i, p]]
            exp = (np.inf if not prev else
                   (date.fromisoformat(dates[t]) - date.fromisoformat(dates[prev[-1]])).days)
            assert got[p] == exp, (t, p, got[p], exp)
    lab = S.staleness_bin([0, 1, 2, 3, 4, 7, 8, 14, 15, np.inf])
    assert lab.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    obs = rng.random((40, 50)) < 0.05
    dy, dx = S.pixel_size_km(40.0)
    got = S.distance_to_observed_km(obs, 40.0)
    oy, ox = np.nonzero(obs)
    for (i, j) in [(0, 0), (13, 27), (39, 49), (20, 1)]:
        exp = np.min(np.hypot((oy - i) * dy, (ox - j) * dx))
        assert abs(got[i, j] - exp) < 1e-9
    assert abs(dy - 0.4626) < 0.002 and abs(dx - 0.3553) < 0.002           # ~463 m x 355 m at 40N
    assert S.distance_bin([0, 0.49, 0.5, 4.99, 5.0, 12.0]).tolist() == [0, 0, 1, 9, 10, 10]
    edges = list(np.arange(1, 10)) + [20.0]
    assert S.brightness_decile([0.5, 1.0, 1.5, 9.5, 25.0], edges).tolist() == [0, 1, 1, 9, 10]
    print("strata helper checks PASS")


if __name__ == "__main__":
    test_closed_form()
    test_strata()
    test_banked_t0()
    print("METRIC TESTS PASS")
