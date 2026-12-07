"""exogenous-prior-senseiver-ntl/exo_loader.py

``ExoLoader`` — ``RetrievalLoader`` (frozen, imported, NOT modified) plus **exogenous
daytime channels on the E2 prior-image stream**.

WHY A NEW CHANNEL TYPE. ``de_loader.E2_CHANNELS`` holds ``mean`` / ``p_std`` / ``gradmag``
/ ``mean3x3`` / ``std3x3`` — every one of them a statistic of the SAME nighttime brightness
quantity as the target. Phase 3 showed what that is worth: ``p_std30`` added ``+0.0002``
and ``gradmag`` gave it all back. These channels are different in kind: NDVI and daytime
RGB are **exogenous**, from an instrument and a time of day the NTL pipeline has never
seen. They enter through a SEPARATE config key (``exo_channels``) so ``de_loader``'s
validated channel table is untouched and an endogenous/exogenous mix-up is impossible.

WHAT IS INHERITED, UNCHANGED, BY IMPORT
  * strict (< t) prior anchor and its refit standardisers   (DualEncoderLoader)
  * the REU-faithful cloud mask, f_p block, date gate       (PriorAblationLoader)
  * the seeded ``(seed, epoch, idx)`` batch RNG             (DualEncoderLoader)
  * the 2023 validation split                               (RetrievalLoader / retr_split)
  * ``prior_image``'s pooling + PE contract                 (prior_encoder.grid_cells)

WHAT IS ADDED. ``prior_image(t)`` gains N extra planes, appended AFTER the endogenous
ones, so an arm's first channels are byte-identical to the E2[mean] control and the arms
differ by exactly the added planes:

    E2[mean]            -> [p30]                                    1 ch
    E2[mean, NDVI]      -> [p30, ndvi]                              2 ch
    E2[mean, RGB]       -> [p30, red, green, blue]                  4 ch
    E2[mean, NDVI, RGB] -> [p30, ndvi, red, green, blue]            5 ch

The exogenous planes are STATIC (one 2023 composite shared by every frame), so they are
pooled and standardised once at construction and hstacked per frame — no per-frame work.

STANDARDISATION (Invariant: "the same way existing E2 channels are standardised").
``de_loader.prior_image`` z-scores each endogenous channel with train-frame-only statistics
from ``prior_feat_std_strict.json``, fit over available pixels of 12 randomly drawn train
frames. The exogenous planes get the identical treatment from an identical fit —
``_fit_exo_std``: rng seed 0, 12 frames, 4,096 available pixels each, per-channel mean/sd —
with ONE tightening: it draws from ``self.train_ind`` AFTER the validation split has been
applied, so it sees only ``<= 2022`` frames. (The inherited cache was fit on the full
2012-2023 pool; the retrieval line verified none of its 12 frames fell in 2023. The new
statistic does not need that verification because it cannot include 2023 by construction.)
The cache lands in THIS project's ``data/``; nothing outside this folder is written.

PRIOR-DROPOUT reaches the new channels for free and by design: ``de_model`` zeroes the
whole E2 prior image per frame with p = ``e2_prior_dropout``, and the exogenous planes are
part of that image. Invariant 4 holds for the new stream without a line of model code.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "dual-encoder-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paths                                              # noqa: F401,E402  frozen sys.path wiring
from retr_loader import RetrievalLoader                   # noqa: E402  FROZEN, imported
from prior_encoder import pool_prior                      # noqa: E402  FROZEN, imported

DATA = HERE / "data"
EXO_NPZ = DATA / "exo_layers.npz"          # Rung 1: Sentinel-2 NDVI + daytime RGB
AEF_NPZ = DATA / "aef_layers.npz"          # Rung 2: AlphaEarth embeddings (+ PCA)

# Each SOURCE is one built npz. A plane name is resolved to its source by lookup, so the
# two rungs coexist without either knowing about the other, and a Rung-1 arm reconstructed
# from an old checkpoint resolves EXACTLY as before (the ndvi/rgb names still map to
# exo_layers.npz, in the same order).
SOURCES = {"s2": dict(path=EXO_NPZ, builder="scripts/build_exo_layers.py"),
           "aef": dict(path=AEF_NPZ, builder="scripts/build_aef_layers.py")}

AEF_RAW = tuple(f"aef{i:02d}" for i in range(64))
AEF_PCA16 = tuple(f"aefpc{i:02d}" for i in range(16))

# config token -> the plane(s) it expands to, in fixed order
EXO_GROUPS = {
    # -- Rung 1 (Sentinel-2). ORDER IS FROZEN: trained checkpoints depend on it. --
    "ndvi": ("ndvi",), "rgb": ("red", "green", "blue"),
    "red": ("red",), "green": ("green",), "blue": ("blue",),
    # -- Rung 2 (AlphaEarth Foundations). Group tokens carry an underscore so they can
    #    never collide with a raw plane name (aef00..aef63): "aef16" WAS both the PCA-16
    #    group and the 17th raw band, which broke checkpoint round-tripping. --
    "aef_64": AEF_RAW,         # the full 64-D learned embedding
    "aef_pca16": AEF_PCA16,    # PCA-16 of it: dimensionality vs information
}

# which source owns which plane name
_PLANE_SOURCE = {}
for _n in ("ndvi", "red", "green", "blue"):
    _PLANE_SOURCE[_n] = "s2"
for _n in AEF_RAW + AEF_PCA16:
    _PLANE_SOURCE[_n] = "aef"


def expand_exo(tokens):
    """['ndvi', 'rgb'] -> ['ndvi', 'red', 'green', 'blue'] (order fixed, dups rejected).

    IDEMPOTENT: a checkpoint stores the already-expanded plane list in its hparams (the
    loader writes ``data_config["exo_channels"] = self.exo_channels``), so at eval time this
    is called on plane names, not group tokens. A known plane name passes through unchanged;
    ``expand_exo(expand_exo(x)) == expand_exo(x)`` for every config in this project."""
    out = []
    for t in tokens:
        t = str(t).lower()
        if t in _PLANE_SOURCE:          # plane names FIRST: a stored list must round-trip
            planes = (t,)
        elif t in EXO_GROUPS:
            planes = EXO_GROUPS[t]
        else:
            raise ValueError(f"unknown exo channel {t!r}; have groups {sorted(EXO_GROUPS)} "
                             f"or a registered plane name")
        for p in planes:
            if p in out:
                raise ValueError(f"exo channel {p!r} requested twice via {tokens}")
            out.append(p)
    return out


def _load_npz(path, builder):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found — run {builder} first")
    z = np.load(path, allow_pickle=False)
    names = [str(s) for s in z["channels"]]
    layers = z["layers"].astype(np.float32)
    meta = json.loads(str(z["meta"]))
    return {n: layers[i] for i, n in enumerate(names)}, meta


def load_exo(path=EXO_NPZ):
    """Rung-1 loader, kept with its original signature (used by exo_qa)."""
    return _load_npz(path, SOURCES["s2"]["builder"])


def load_planes(names):
    """({name: (H, W)}, {source: meta}) for an arbitrary mix of Rung-1 and Rung-2 planes.

    Only the sources actually referenced are opened, so a Rung-1 arm never requires the
    AlphaEarth product to exist (and vice versa)."""
    want = {}
    for n in names:
        src = _PLANE_SOURCE.get(n)
        if src is None:
            raise ValueError(f"no source registered for exo plane {n!r}")
        want.setdefault(src, []).append(n)
    planes, metas = {}, {}
    for src, ns in want.items():
        got, meta = _load_npz(SOURCES[src]["path"], SOURCES[src]["builder"])
        metas[src] = meta
        for n in ns:
            if n not in got:
                raise ValueError(f"plane {n!r} missing from {SOURCES[src]['path']}")
            planes[n] = got[n]
    return planes, metas


class ExoLoader(RetrievalLoader):
    def __init__(self, data_config):
        super().__init__(data_config)                      # frozen behaviour, untouched
        self.exo_channels = expand_exo(data_config.get("exo_channels", []) or [])
        self._exo_cols = None

        if self.exo_channels:
            if not self.dual_encoder:
                raise ValueError("exo_channels requires dual_encoder: true (they ride the "
                                 "E2 prior-image stream)")
            planes, self.exo_meta = load_planes(self.exo_channels)
            for name in self.exo_channels:
                r = planes[name]
                if r.shape != (self.H, self.W):
                    raise ValueError(f"exo layer {name} is {r.shape}, field is "
                                     f"{(self.H, self.W)} — grids disagree")
                if not np.isfinite(r).all():
                    raise ValueError(f"exo layer {name} carries non-finite values")
            mean, std = self._fit_exo_std(planes)
            cols = [(pool_prior(planes[n], self.prior_stride) - mean[i]) / std[i]
                    for i, n in enumerate(self.exo_channels)]
            self._exo_cols = np.stack(cols, axis=1).astype(np.float32)
            data_config["e2_prior_ch"] = len(self.e2_channels) + len(self.exo_channels)
            data_config["exo_channels"] = list(self.exo_channels)
            src = "; ".join(
                (f"S2 {m['date_start']}..{m['date_end']} ({m['n_scenes_used']} scenes)"
                 if k == "s2" else f"AlphaEarth {m['year']} ({m['collection']})")
                for k, m in self.exo_meta.items())
            shown = (self.exo_channels if len(self.exo_channels) <= 6
                     else self.exo_channels[:3] + ["..."] + self.exo_channels[-2:])
            print(f"[ExoLoader] EXOGENOUS E2 channels {shown} "
                  f"(+{len(self.exo_channels)} planes -> e2_prior_ch="
                  f"{data_config['e2_prior_ch']}); source: {src}", flush=True)
        else:
            data_config["exo_channels"] = []
            print("[ExoLoader] no exogenous channels (endogenous control arm)", flush=True)

    # ── standardiser, mirroring DualEncoderLoader._fit_fp_strict ────────────
    def _fit_exo_std(self, planes, n_frames=12, per_frame_pix=4096):
        """Per-channel (mean, sd) over available pixels of 12 train frames, rng seed 0 —
        the same recipe, the same draw size and the same pixel population as the inherited
        f_p standardiser, but drawn from the POST-SPLIT train pool (<= 2022)."""
        key = ("_".join(self.exo_channels) if len(self.exo_channels) <= 6
               else f"{self.exo_channels[0]}-{self.exo_channels[-1]}"
                    f"_n{len(self.exo_channels)}")
        cache = DATA / f"exo_feat_std_{key}.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            if d.get("channels") == list(self.exo_channels):
                return (np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32))
        rng = np.random.default_rng(0)
        train_idx = self.train_ind.numpy()
        pick = rng.choice(train_idx, size=min(n_frames, train_idx.size), replace=False)
        flat = np.stack([planes[n].reshape(-1) for n in self.exo_channels], axis=1)
        cols = []
        for t in pick:
            avail = np.where(self.mask[int(t)].reshape(-1))[0]
            if avail.size == 0:
                continue
            sub = avail[rng.permutation(avail.size)[:per_frame_pix]]
            cols.append(flat[sub])
        allc = np.concatenate(cols, 0)
        mean = allc.mean(0).astype(np.float32)
        std = (allc.std(0) + 1e-6).astype(np.float32)
        years = sorted({int(self.year[int(t)]) for t in pick})
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(channels=list(self.exo_channels),
                                         mean=mean.tolist(), std=std.tolist(),
                                         n_frames=int(len(pick)), per_frame_pix=per_frame_pix,
                                         fit_frame_years=years, rng_seed=0), indent=2))
        print(f"[ExoLoader] exo standardiser fit on {len(pick)} train frames "
              f"(years {years[0]}..{years[-1]}): "
              + "  ".join(f"{n} mu={mean[i]:+.4f} sd={std[i]:.4f}"
                          for i, n in enumerate(self.exo_channels)), flush=True)
        return mean, std

    # ── the only behavioural override ───────────────────────────────────────
    def prior_image(self, t):
        """(n_cells, n_ch) — the frozen endogenous block, then the static exogenous block.

        The endogenous columns are produced by ``DualEncoderLoader.prior_image`` verbatim,
        so an ``exo_channels: []`` arm is bit-identical to the frozen E2 code path."""
        base = super().prior_image(t)
        if self._exo_cols is None:
            return base
        return np.concatenate([base, self._exo_cols], axis=1).astype(np.float32)
