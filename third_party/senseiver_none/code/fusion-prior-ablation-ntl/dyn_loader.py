"""fusion-prior-ablation-ntl/dyn_loader.py

``DynLoader`` — ``CovLoader`` (exogenous line, imported, NOT modified) plus **per-night
("dynamic") planes on the E2 prior-image stream**.

Every E2 input tested before this experiment was STATIC across nights (p30 statistics,
a 2023 Sentinel-2 composite, a 2023 AlphaEarth embedding). The three streams added here
change from night to night and are tied to how a given night's radiance is formed:

    snow    VNP46A2 snow/ice flag for night t, per pixel (QF bit 10 | Snow_Flag == 1).
            Snow raises surface albedo, so the same lamps read brighter. It comes from the
            VIIRS snow/ice test, not from the DNB radiance, and it is defined under cloud
            as well, so it is available at every pixel being filled.
            Source: anchor-ntl/data_products/qf_columbus.npz (read-only input).
    precip  log1p of the GPM IMERG V07 rainfall in the 24 h ending at the overpass, 0.1 deg,
            bilinearly interpolated to the VIIRS grid. Proxy for wet surfaces (specular,
            darker) and residual atmospheric moisture/aerosol. Built by
            scripts/build_precip.py.
    time    a time encoding of night t: [sin, cos](2 pi doy / 365.25) and
            [sin, cos](2 pi dow / 7), broadcast as 4 constant planes. E2's token MLP then
            learns the embedding, i.e. E2 doubles as the time encoder. Timestamp-only.
    p10     the strict short-window prior: per-pixel mean of the last 10 clear observations
            strictly before night t (``strict_priors.build_strict_stats(window=10)``, same
            ring buffer and fallback ladder as p30). Tests whether a faster-tracking prior
            helps E2, either beside p30 or instead of it (``e2_drop_p30``).

Layout: ``[p30 (endogenous, bit-identical to the control) | dyn planes...]``.
With ``e2_drop_p30: true`` the p30 plane is removed from E2 only (layout ``[dyn planes...]``);
the decoder's f_p block and the residual anchor still use p30, so the arm changes E2's input
and nothing else.

STANDARDISATION. snow, precip and p10 are z-scored with statistics over ALL pixels of ALL train
frames (<= 2022). (The exogenous recipe samples 12 frames; that is unsafe for snow, which is
present on only ~19 % of nights — 12 random frames can easily be all snow-free, giving
sd ~ 0.) The time planes are left raw: bounded, centred sin/cos pairs.

Prior-dropout covers the new planes for free: ``de_model`` zeroes the whole E2 image per
frame with p = ``e2_prior_dropout``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "exogenous-prior-senseiver-ntl", ROOT / "dual-encoder-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paths                                              # noqa: F401,E402
import columbus_data                                      # noqa: E402
from columbus_loader import frame_covariates              # noqa: E402  FROZEN, imported
from cov_loader import CovLoader                          # noqa: E402  imported, unmodified
from prior_encoder import pool_prior                      # noqa: E402

DATA = HERE / "data"
SNOW_NPZ = ROOT / "anchor-ntl" / "data_products" / "qf_columbus.npz"
PRECIP_NPZ = DATA / "precip_imerg.npz"
P10_NPY = ROOT / "dual-encoder-senseiver-ntl" / "data" / "p_mean10_strict.npy"
CMVIT_SPLIT = DATA / "cmvit_split.json"

TIME_PLANES = ("time_sin_doy", "time_cos_doy", "time_sin_dow", "time_cos_dow")
DYN_GROUPS = {"snow": ("snow",), "precip": ("precip",), "time": TIME_PLANES,
              "p10": ("p10",)}
_PLANES = {p for g in DYN_GROUPS.values() for p in g}


def expand_dyn(tokens):
    """['snow', 'time'] -> ['snow', 'time_sin_doy', ...]; idempotent on plane names."""
    out = []
    for t in tokens or []:
        t = str(t).lower()
        planes = (t,) if t in _PLANES else DYN_GROUPS.get(t)
        if planes is None:
            raise ValueError(f"unknown dyn channel {t!r}; have {sorted(DYN_GROUPS)}")
        for p in planes:
            if p in out:
                raise ValueError(f"dyn channel {p!r} requested twice via {tokens}")
            out.append(p)
    return out


def _bilinear_weights(H, W, lon_c, lat_c, transform):
    """(idx (P,4), w (P,4)) mapping the coarse IMERG grid onto VIIRS pixel centres."""
    a, _, c, _, e, f = transform
    lon = c + a * (np.arange(W) + 0.5)
    lat = f + e * (np.arange(H) + 0.5)
    dx, dy = lon_c[1] - lon_c[0], lat_c[1] - lat_c[0]          # dy < 0 (north-up)
    fx = (lon - lon_c[0]) / dx
    fy = (lat - lat_c[0]) / dy
    if fx.min() < 0 or fx.max() > lon_c.size - 1 or fy.min() < 0 or fy.max() > lat_c.size - 1:
        raise ValueError("VIIRS grid falls outside the IMERG cell-centre hull")
    x0 = np.minimum(np.floor(fx).astype(int), lon_c.size - 2); tx = fx - x0
    y0 = np.minimum(np.floor(fy).astype(int), lat_c.size - 2); ty = fy - y0
    Y0, X0 = np.meshgrid(y0, x0, indexing="ij"); TY, TX = np.meshgrid(ty, tx, indexing="ij")
    nx = lon_c.size
    idx = np.stack([Y0 * nx + X0, Y0 * nx + X0 + 1, (Y0 + 1) * nx + X0, (Y0 + 1) * nx + X0 + 1],
                   -1).reshape(-1, 4)
    w = np.stack([(1 - TY) * (1 - TX), (1 - TY) * TX, TY * (1 - TX), TY * TX], -1).reshape(-1, 4)
    return idx.astype(np.int64), w.astype(np.float32)


def load_cmvit_split():
    """(train, val, test) frame indices of the CMViT-window protocol
    (scripts/build_cmvit_split.py; train <= 2023-03-11, val 2023-03-12..2024-03-11,
    test = CMViT's 171 scenes 2024-03-12..2025-01-30)."""
    d = json.loads(CMVIT_SPLIT.read_text())
    return tuple(np.asarray(d[k]["idx"], np.int64) for k in ("train", "val", "test"))


class DynLoader(CovLoader):
    def __init__(self, data_config):
        super().__init__(data_config)                      # inherited behaviour, untouched
        self.protocol = str(data_config.get("protocol", "legacy_2024"))
        if self.protocol == "cmvit_pub":
            self._apply_cmvit_split(data_config)
        elif self.protocol != "legacy_2024":
            raise ValueError(f"protocol must be cmvit_pub|legacy_2024, got {self.protocol!r}")
        data_config["protocol"] = self.protocol
        self.dyn_channels = expand_dyn(data_config.get("dyn_channels", []))
        data_config["dyn_channels"] = list(self.dyn_channels)
        self.e2_drop_p30 = bool(data_config.get("e2_drop_p30", False))
        data_config["e2_drop_p30"] = self.e2_drop_p30
        if self.e2_drop_p30 and (list(self.e2_channels) != ["mean"] or self.exo_channels
                                 or not self.dyn_channels):
            raise ValueError("e2_drop_p30 needs e2_channels ['mean'], no exo_channels and at "
                             "least one dyn channel (E2 would otherwise be empty)")
        self.n_base = len(self.e2_channels) + len(self.exo_channels) - int(self.e2_drop_p30)
        data_config["e2_prior_ch"] = self.n_base + len(self.dyn_channels)
        if not self.dyn_channels:
            print("[DynLoader] no dynamic channels (p30-only control arm)", flush=True)
            return
        if not self.dual_encoder:
            raise ValueError("dyn_channels requires dual_encoder: true")

        dates = [str(s)[:10] for s in columbus_data.frame_dates()]
        self._P = self.H * self.W
        self.dyn_std = {}
        train = self.train_ind.numpy()

        if "snow" in self.dyn_channels:
            z = np.load(SNOW_NPZ)
            if [str(s) for s in z["dates"]] != dates:
                raise ValueError("snow-flag dates do not match the frame stack 1:1")
            if tuple(int(v) for v in z["shape"]) != (self.H, self.W):
                raise ValueError("snow-flag grid != field grid")
            self._snow = z["snow"]                          # (T, P/8) bit-packed
            cnt = np.unpackbits(self._snow[train], axis=1)[:, :self._P].sum(dtype=np.int64)
            m = float(cnt) / (train.size * self._P)
            self.dyn_std["snow"] = (m, float(np.sqrt(m * (1 - m))) + 1e-6)

        if "precip" in self.dyn_channels:
            if not PRECIP_NPZ.exists():
                raise FileNotFoundError(f"{PRECIP_NPZ} missing — run scripts/build_precip.py")
            z = np.load(PRECIP_NPZ)
            if [str(s) for s in z["dates"]] != dates:
                raise ValueError("precip dates do not match the frame stack 1:1")
            self._precip = np.log1p(z["precip"].astype(np.float32))   # (T, ny, nx)
            tr = _ntl_transform()
            self._pidx, self._pw = _bilinear_weights(self.H, self.W, z["lon_c"], z["lat_c"], tr)
            v = self._precip[train]
            self.dyn_std["precip"] = (float(v.mean()), float(v.std()) + 1e-6)

        if any(p.startswith("time_") for p in self.dyn_channels):
            self._time = frame_covariates(columbus_data.frame_dates()).astype(np.float32)

        if "p10" in self.dyn_channels:
            if not P10_NPY.exists():
                raise FileNotFoundError(f"{P10_NPY} missing — run "
                                        "strict_priors.build_strict_stats(window=10)")
            self._p10 = np.load(P10_NPY).reshape(-1, self._P)       # (T, P) normalised
            if self._p10.shape[0] != len(dates):
                raise ValueError("p10 bank frames do not match the frame stack 1:1")
            v = self._p10[train]
            self.dyn_std["p10"] = (float(v.mean(dtype=np.float64)),
                                   float(v.std(dtype=np.float64)) + 1e-6)

        stats = {k: [round(a, 5), round(b, 5)] for k, (a, b) in self.dyn_std.items()}
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / f"dyn_std_{'_'.join(sorted(self.dyn_std)) or 'none'}.json").write_text(
            json.dumps(dict(stats=stats, fit="all pixels of all train frames (<= 2022)",
                            n_train_frames=int(train.size)), indent=2))
        print(f"[DynLoader] DYNAMIC E2 channels {self.dyn_channels}"
              f"{' (p30 DROPPED from E2)' if self.e2_drop_p30 else ''} -> e2_prior_ch="
              f"{data_config['e2_prior_ch']}; z-score (mean, sd) {stats}", flush=True)

    def _apply_cmvit_split(self, data_config):
        """Replace the inherited paper_year/2023-val split with the CMViT-window split.
        Runs before any statistic below is fit, so the dyn standardisers see train only.
        (The inherited strict standardisers are cached fits on 12 frames, none in 2023.)

        ``train_on_val: true`` is CMViT's own training regime: the validation year is folded
        into training (train = all 2,176 usable scenes <= 2024-03-11, CMViT's exact training
        set) and there is no validation set, so the checkpoint is the final epoch."""
        import torch
        tr, va, te = load_cmvit_split()
        assert int(self.year[te].min()) >= 2024 and not (set(tr) | set(va)) & set(te)
        self.train_on_val = bool(data_config.get("train_on_val", False))
        data_config["train_on_val"] = self.train_on_val
        if self.train_on_val:
            tr, va = np.sort(np.concatenate([tr, va])), va[:0]
        self.train_ind = torch.as_tensor(tr, dtype=torch.long)
        self.val_ind = torch.as_tensor(va, dtype=torch.long)
        self.test_ind = torch.as_tensor(te, dtype=torch.long)
        self.batch_frames = min(int(self.batch_frames), int(tr.size))
        self.num_batches = max(1, int(tr.size) // self.batch_frames)
        data_config["num_batches"] = self.num_batches
        d = columbus_data.frame_dates()
        print(f"[DynLoader] PROTOCOL cmvit_pub — train {tr.size} ({d[tr[0]]}..{d[tr[-1]]}) | "
              + (f"val {va.size} ({d[va[0]]}..{d[va[-1]]})" if va.size else "val NONE (train_on_val)")
              + f" | test {te.size} "
              f"({d[te[0]]}..{d[te[-1]]})  ({self.num_batches} batches/epoch)", flush=True)

    def _plane(self, t, name):
        if name == "snow":
            r = np.unpackbits(self._snow[t])[:self._P].astype(np.float32)
        elif name == "p10":
            r = self._p10[t]
        elif name == "precip":
            r = (self._precip[t].reshape(-1)[self._pidx] * self._pw).sum(1)
        else:
            return np.full(self._P, self._time[t, TIME_PLANES.index(name)], np.float32)
        m, s = self.dyn_std[name]
        return ((r - m) / s).astype(np.float32)

    def prior_image(self, t):
        base = super().prior_image(t)
        if not self.dyn_channels:
            return base
        if self.e2_drop_p30:
            base = base[:, 1:]                                 # [p30 | exo] -> [exo]
        t = int(t)
        cols = [pool_prior(self._plane(t, n).reshape(self.H, self.W), self.prior_stride)
                for n in self.dyn_channels]
        return np.concatenate([base, np.stack(cols, 1)], axis=1).astype(np.float32)


# Affine (a, b, c, d, e, f) of the Columbus VIIRS grid, read once from
# <NTL_ROOT>/Columbus/2023/.../VNP46A2_..._t2023_01_01.tif (EPSG:4326, 224 x 224).
# Hard-coded so training needs neither rasterio nor the lab workstation's GeoTIFFs (OSC).
NTL_TRANSFORM = (0.004166666666666684, 0.0, -83.46666666666667,
                 0.0, -0.004166666666666652, 40.46666666666666)


def _ntl_transform():
    return NTL_TRANSFORM
