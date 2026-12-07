"""anchor_ntl/eval/metrics.py — the frozen metric definitions (hashed into PROTOCOL_FREEZE.md).

All point metrics are computed on EVALUATION pixels only (anchor strict-clear AND masked), in
physical radiance (nW cm^-2 sr^-1), per instance = (city, anchor date, mask, seed, method).

Both R^2 definitions are always reported and always named:
  R2_PEARSON = corr(y, yhat)^2                 (squared Pearson; the legacy harness 'R2')
  R2_COD     = 1 - SSE / SST, SST about mean(y) over the instance's eval pixels
               (coefficient of determination; the CMViT manuscript's eq. 14, p.19)
They differ whenever predictions are biased or mis-scaled: R2_PEARSON is invariant to any
affine recalibration of yhat, R2_COD is not and can be negative.

NRMSE_MU  = RMSE / mu_city   (mu from frozen/city_stats.json, manuscript p.19 rule)
NRMSE_IQR = RMSE / IQR_city
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, sobel

EPS = 1e-12


# ── point metrics on evaluation pixels ──────────────────────────────────────────────
def r2_pearson(y, yhat):
    y = np.asarray(y, np.float64); yhat = np.asarray(yhat, np.float64)
    yc, pc = y - y.mean(), yhat - yhat.mean()
    den = np.sqrt((yc * yc).sum() * (pc * pc).sum())
    return float((yc * pc).sum() / den) ** 2 if den > EPS else float("nan")


def r2_cod(y, yhat):
    y = np.asarray(y, np.float64); yhat = np.asarray(yhat, np.float64)
    sst = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - yhat) ** 2).sum() / sst) if sst > EPS else float("nan")


def point_metrics(y, yhat, mu, iqr, tail_edges=None):
    """dict of every point metric. `tail_edges` = (q90, q99) city radiance thresholds from
    training years; tail relative error = sum|e| / sum y over pixels with y above the edge
    (GT-defined slice: descriptive, selection-biased by construction — never used to rank
    calibration claims)."""
    y = np.asarray(y, np.float64); yhat = np.asarray(yhat, np.float64)
    e = yhat - y
    rmse = float(np.sqrt((e * e).mean()))
    ly, lp = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(yhat, 0, None))
    out = dict(N=int(y.size), R2_PEARSON=r2_pearson(y, yhat), R2_COD=r2_cod(y, yhat),
               RMSE=rmse, NRMSE_MU=rmse / mu, NRMSE_IQR=rmse / iqr,
               MAE=float(np.abs(e).mean()), BIAS=float(e.mean()),
               LOG1P_RMSE=float(np.sqrt(((lp - ly) ** 2).mean())),
               LOG1P_MAE=float(np.abs(lp - ly).mean()))
    if tail_edges is not None:
        for name, edge in zip(("TOP10_RELERR", "TOP1_RELERR"), tail_edges):
            m = y > edge
            out[name] = (float(np.abs(e[m]).sum() / max(y[m].sum(), EPS)) if m.any()
                         else float("nan"))
            out[name.replace("RELERR", "N")] = int(m.sum())
    return out


def coverage(filled_mask_eval):
    """Fraction of evaluation pixels a method returned a value for (before any fallback)."""
    f = np.asarray(filled_mask_eval, bool)
    return float(f.mean()) if f.size else float("nan")


# ── full-tile image metrics (log1p radiance, whole reconstructed 224x224 tile) ───────
def _gauss_win(x, sigma=1.5):
    return gaussian_filter(x, sigma, truncate=3.5, mode="reflect")


def ssim(a, b, data_range=None, sigma=1.5, k1=0.01, k2=0.03, return_cs=False):
    """SSIM (Wang et al. 2004), 11x11-equivalent Gaussian window sigma 1.5."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    L = data_range if data_range is not None else max(a.max(), b.max()) - min(a.min(), b.min())
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    mu_a, mu_b = _gauss_win(a, sigma), _gauss_win(b, sigma)
    saa = _gauss_win(a * a, sigma) - mu_a ** 2
    sbb = _gauss_win(b * b, sigma) - mu_b ** 2
    sab = _gauss_win(a * b, sigma) - mu_a * mu_b
    cs = (2 * sab + c2) / (saa + sbb + c2)
    s = ((2 * mu_a * mu_b + c1) / (mu_a ** 2 + mu_b ** 2 + c1)) * cs
    return (float(s.mean()), float(cs.mean())) if return_cs else float(s.mean())


MS_WEIGHTS = np.array([0.0448, 0.2856, 0.3001])          # first 3 of Wang 2003, renormalised


def ms_ssim(a, b, data_range=None):
    """3-scale MS-SSIM (224 -> 112 -> 56; 5 scales would leave 14 px). Weights = the first
    three Wang-2003 weights renormalised to sum 1."""
    w = MS_WEIGHTS / MS_WEIGHTS.sum()
    L = data_range if data_range is not None else max(np.max(a), np.max(b)) - min(np.min(a), np.min(b))
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    vals = []
    for s in range(len(w)):
        if s == len(w) - 1:
            vals.append(max(ssim(a, b, L), EPS))
        else:
            vals.append(max(ssim(a, b, L, return_cs=True)[1], EPS))
            a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean(axis=(1, 3))
            b = b.reshape(b.shape[0] // 2, 2, b.shape[1] // 2, 2).mean(axis=(1, 3))
    return float(np.prod(np.power(vals, w)))


def sobel_rmse(a, b):
    ga = np.hypot(sobel(a, 0), sobel(a, 1)); gb = np.hypot(sobel(b, 0), sobel(b, 1))
    return float(np.sqrt(((ga - gb) ** 2).mean()))


def power_spectrum_ratio(a, b, n_bins=32):
    """Radially averaged power spectrum of the reconstruction divided by that of the truth,
    averaged over radial bins in log space (1.0 = matched texture; < 1 = over-smooth)."""
    def radial(x):
        F = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean()))) ** 2
        h, w = x.shape
        yy, xx = np.indices((h, w))
        r = np.hypot(yy - h / 2, xx - w / 2)
        bins = np.linspace(1, min(h, w) / 2, n_bins + 1)
        idx = np.digitize(r.ravel(), bins)
        return np.array([F.ravel()[idx == i].mean() for i in range(1, n_bins + 1)])
    pa, pb = radial(np.asarray(a, np.float64)), radial(np.asarray(b, np.float64))
    return float(np.exp(np.mean(np.log((pa + EPS) / (pb + EPS)))))


def image_metrics(pred_tile, truth_tile, truth_valid):
    """On log1p radiance. The truth tile is only known on strict-clear pixels; the metric is
    computed on the full tile with pred substituted where truth is unknown, so it measures
    structure on known pixels without rewarding invented texture under native cloud."""
    t = np.where(truth_valid, truth_tile, pred_tile)
    lp, lt = np.log1p(np.clip(pred_tile, 0, None)), np.log1p(np.clip(t, 0, None))
    L = float(lt.max() - lt.min()) or 1.0
    return dict(SSIM_LOG=ssim(lp, lt, L), MSSSIM_LOG=ms_ssim(lp, lt, L),
                SOBEL_RMSE_LOG=sobel_rmse(lp, lt), PSD_RATIO_LOG=power_spectrum_ratio(lp, lt))


# ── probabilistic ───────────────────────────────────────────────────────────────────
def crps_gaussian(y, mu, sigma):
    from scipy.stats import norm
    y, mu, sigma = (np.asarray(v, np.float64) for v in (y, mu, sigma))
    sigma = np.maximum(sigma, EPS)
    z = (y - mu) / sigma
    return float(np.mean(sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))


def crps_ensemble(y, samples):
    """samples: (M, N). Unbiased-in-M 'fair' estimator is NOT used; this is the standard
    E|X-y| - 0.5 E|X-X'| (Gneiting & Raftery 2007), computed via sorting in O(M log M)."""
    s = np.sort(np.asarray(samples, np.float64), axis=0)
    y = np.asarray(y, np.float64)
    M = s.shape[0]
    t1 = np.abs(s - y[None]).mean(0)
    i = np.arange(1, M + 1)[:, None]
    t2 = ((2 * i - M - 1) * s).sum(0) / (M * M)
    return float((t1 - t2).mean())


def interval_coverage(y, lo, hi):
    y = np.asarray(y); return float(((y >= lo) & (y <= hi)).mean())


# ── temporal (per-pixel series over test-year dates) ────────────────────────────────
def temporal_metrics(truth_series, pred_series):
    """truth/pred: (T, P) with NaN where not evaluable; dates must be consecutive anchors of
    one city. Returns correlation of day-to-day differences and lag-1 autocorrelation error,
    pooled over pixels with >= 3 consecutive evaluable pairs."""
    t = np.asarray(truth_series, np.float64); p = np.asarray(pred_series, np.float64)
    dt, dp = np.diff(t, axis=0), np.diff(p, axis=0)
    ok = np.isfinite(dt) & np.isfinite(dp)
    if ok.sum() < 3:
        return dict(DIFF_CORR=float("nan"), LAG1_AC_ERR=float("nan"))
    diff_corr = float(np.corrcoef(dt[ok], dp[ok])[0, 1])

    def lag1(x):
        a, b = x[:-1], x[1:]
        m = np.isfinite(a) & np.isfinite(b)
        return np.corrcoef(a[m], b[m])[0, 1] if m.sum() >= 3 else np.nan
    errs = [abs(lag1(p[:, j]) - lag1(t[:, j])) for j in range(t.shape[1])]
    errs = [e for e in errs if np.isfinite(e)]
    return dict(DIFF_CORR=diff_corr, LAG1_AC_ERR=float(np.mean(errs)) if errs else float("nan"))


def preserved_observed(pred_tile, y_obs_tile, observed_mask, tol=1e-3):
    """Fraction of observed (input) pixels a method returns unchanged (|d| <= tol)."""
    m = np.asarray(observed_mask, bool)
    return float((np.abs(pred_tile[m] - y_obs_tile[m]) <= tol).mean()) if m.any() else float("nan")
