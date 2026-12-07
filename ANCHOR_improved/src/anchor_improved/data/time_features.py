"""anchor_improved/data/time_features.py — calendar features of a target night.

Date convention (reports/assumptions.md A5): a VNP46A2 daily file dated d over Columbus holds
the S-NPP overpass at ~01:30 local solar time = ~07:00 UTC on d, i.e. 02:00 EST / 03:00 EDT on
the same LOCAL calendar date d. So the local acquisition date is the file date; the night is
the evening of d-1 into the morning of d. Day-of-week uses that local date.

Features (each group switchable):
  annual   sin/cos(2 pi (doy - 1) / D), D = 365 or 366 (actual year length)
  weekly   sin/cos(2 pi dow / 7), dow Monday = 0
  trend    (decimal year - 2012.0) / 13.0, the train-period origin/scale (2012-07 .. 2023-03 train)
  month    one-hot(12)
  holiday  [US federal holiday (observed), day before, day after] for the target local date
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

import numpy as np

GROUP_DIMS = {"annual": 2, "weekly": 2, "trend": 1, "month": 12, "holiday": 3}
TREND_Y0, TREND_SCALE = 2012.0, 13.0


def _nth_weekday(y, m, wd, n):
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(y, m, wd):
    d = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _observed(d):
    return d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d


@lru_cache(maxsize=None)
def us_federal_holidays(y: int) -> frozenset:
    """US federal holidays (5 U.S.C. 6103), observed dates; Juneteenth from 2021."""
    fixed = [date(y, 1, 1), date(y, 7, 4), date(y, 11, 11), date(y, 12, 25)]
    if y >= 2021:
        fixed.append(date(y, 6, 19))
    days = {_observed(d) for d in fixed}
    days |= {_nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3), _last_weekday(y, 5, 0),
             _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 10, 0, 2), _nth_weekday(y, 11, 3, 4)}
    return frozenset(days)


def is_holiday(d: date) -> bool:
    return d in us_federal_holidays(d.year)


def features(iso: str, groups) -> np.ndarray:
    d = date.fromisoformat(iso)
    out = []
    for g in groups:
        if g == "annual":
            D = 366 if (d.year % 4 == 0 and (d.year % 100 != 0 or d.year % 400 == 0)) else 365
            a = 2 * np.pi * (d.timetuple().tm_yday - 1) / D
            out += [np.sin(a), np.cos(a)]
        elif g == "weekly":
            a = 2 * np.pi * d.weekday() / 7
            out += [np.sin(a), np.cos(a)]
        elif g == "trend":
            D = (date(d.year + 1, 1, 1) - date(d.year, 1, 1)).days
            yf = d.year + (d.timetuple().tm_yday - 1) / D
            out += [(yf - TREND_Y0) / TREND_SCALE]
        elif g == "month":
            oh = np.zeros(12)
            oh[d.month - 1] = 1
            out += list(oh)
        elif g == "holiday":
            out += [float(is_holiday(d)), float(is_holiday(d + timedelta(days=1))),
                    float(is_holiday(d - timedelta(days=1)))]
        else:
            raise ValueError(f"unknown time feature group {g!r}")
    return np.asarray(out, np.float32)


def dim(groups) -> int:
    return sum(GROUP_DIMS[g] for g in groups)


def frame_calendar(iso: str) -> np.ndarray:
    """annual + weekly of a history frame's own date (4 values)."""
    return features(iso, ("annual", "weekly"))
