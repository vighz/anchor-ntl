"""exogenous-prior-senseiver-ntl/cov_loader.py

``CovLoader`` — turns on the **dead temporal covariates**: day-of-year and day-of-week.

WHY THIS ARM EXISTS. Four axes have now failed to move the median-R2 ceiling, and every
input tested so far has been *spatial*: the prior image, its statistics, its gradients, and
(Rung 1) exogenous daytime surface structure. Day-of-week and day-of-year are the one thing
none of them supplied — **night-specific temporal information**. Nightlights have a real
weekly cycle (commercial/industrial lighting differs Sat/Sun from Tue) and a real seasonal
cycle (snow albedo, foliage occlusion of streetlights, sunset time vs the fixed VIIRS
overpass). The machinery to feed them has existed in this repo since the beginning and has
been switched **off** the whole time: ``cond_loader.py:113`` hard-writes ``n_cov = 0``.

    columbus_loader.frame_covariates ->
        [sin(2*pi*doy/365.25), cos(2*pi*doy/365.25), sin(2*pi*dow/7), cos(2*pi*dow/7)]

They are frame-level (never per-query) and derived **only from the timestamp**, never from
field values, so they are leakage-safe: the date of the night being filled is known to any
real deployment. Note this is a *different* date feature from the one Phase 0.2 gated off
(``p_stale`` = days since the pixel's previous clear observation, still gated off here); the
Claim-1 finding was about ``p_stale`` specifically and does not transfer.

HOW THEY ARE WIRED — no frozen code is modified. The whole prior-tensor layout downstream
is driven by ``n_prior``:

    stats  = prior[..., :n_prior]              -> decoder query AND trust gate
    p_raw  = prior[..., n_prior:n_prior+1]
    f_p    = prior[..., n_prior+1 : n_prior+1+n_fp]

so appending the 4 covariates to the **stats** block and moving ``n_prior`` 4 -> 8 delivers
them on exactly the two paths ``p_stale`` uses, with every offset recomputed automatically:

    [stats4 | cov4 | p_raw | f_p5]     width 14,  n_prior = 8

``DATE_COL = 1`` still indexes ``p_stale`` (the covariates are appended *after* the four
stats), so the date gate keeps working untouched.

STANDARDISATION. The four stats are z-scored; the covariates are **not**, deliberately —
they are sin/cos pairs, already in [-1, 1] and already centred, and z-scoring a bounded
cyclic encoding against a 12-frame sample would only add sampling noise. This matches how
``columbus_loader`` feeds them on its own FiLM path.

THE PAIRED CONTROL. Adding 4 columns widens the decoder query and the gate, so it changes
the parameter count as well as the information. ``covariates: zeroed`` keeps the identical
14-wide layout and identical parameters but writes zeros into the covariate columns — the
same methodology Phase 0.2 used for the date gate. The A/B between ``live`` and ``zeroed``
therefore isolates the **information**, not the capacity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "dual-encoder-senseiver-ntl"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import paths                                              # noqa: F401,E402
import columbus_data                                      # noqa: E402
from columbus_loader import frame_covariates, N_COV       # noqa: E402  FROZEN, imported
from exo_loader import ExoLoader                          # noqa: E402

COV_NAMES = ("sin_doy", "cos_doy", "sin_dow", "cos_dow")
MODES = ("off", "live", "zeroed")


class CovLoader(ExoLoader):
    def __init__(self, data_config):
        self.covariates = str(data_config.get("covariates", "off")).lower()
        if self.covariates not in MODES:
            raise ValueError(f"covariates must be one of {MODES}, got {self.covariates!r}")
        super().__init__(data_config)                      # frozen behaviour, untouched
        self._n_stats_base = int(data_config["n_prior"])   # 4, as cond_loader set it

        if self.covariates == "off":
            self.frame_cov = None
            data_config["covariates"] = "off"
            print("[CovLoader] temporal covariates OFF (frozen-protocol behaviour)",
                  flush=True)
            return

        self.frame_cov = frame_covariates(columbus_data.frame_dates()).astype(np.float32)
        if self.frame_cov.shape[1] != N_COV:
            raise ValueError(f"expected {N_COV} covariates, got {self.frame_cov.shape[1]}")
        if self.covariates == "zeroed":
            self.frame_cov = np.zeros_like(self.frame_cov)

        data_config["n_prior"] = self._n_stats_base + N_COV        # 4 -> 8
        data_config["n_cov"] = 0     # NOT the ConditionedKNNDecoder path; they ride in stats
        data_config["covariates"] = self.covariates
        nz = int((np.abs(self.frame_cov).sum(1) > 0).sum())
        print(f"[CovLoader] temporal covariates {self.covariates.upper()} "
              f"{list(COV_NAMES)} -> n_prior {self._n_stats_base} -> "
              f"{data_config['n_prior']}; {nz}/{self.frame_cov.shape[0]} frames non-zero",
              flush=True)

    def build_prior(self, t, s_idx, q_idx):
        """[stats4 | cov4 | p_raw | f_p5] — the covariates spliced in after the stats so
        every downstream offset follows from ``n_prior`` with no frozen-code change."""
        base = super().build_prior(t, s_idx, q_idx)         # [stats4 | p_raw | f_p...]
        if self.frame_cov is None:
            return base
        k = self._n_stats_base
        cov = np.repeat(self.frame_cov[int(t)][None], base.shape[0], axis=0)
        return np.concatenate([base[:, :k], cov, base[:, k:]], axis=1).astype(np.float32)
