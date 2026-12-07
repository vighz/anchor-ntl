"""anchor_ntl/splits.py — per-city date windows (single source of truth).

Each city's TEST window starts the day after the released CMViT checkpoint's reconstructed
training cut-off (CMVIT_CHECKPOINTS.md), so no CMViT row is ever scored on a date it trained on:
  Columbus 2024-03-12 (manuscript Table 1 confirms), Phoenix 2024-01-15, Paris 2024-01-19,
  Xi'an 2024-01-03; Cairo (no checkpoint, no published count) and DFW (ambiguous, diverged
  fine-tune) use the Columbus date, 2024-03-12 (user decision 2026-10-14).
Our models are shifted back one year, exactly as the cmvit_pub protocol does for Columbus
(fusion-prior-ablation-ntl/data/cmvit_split.json):
  train  <= first_test - 1 year - 1 day
  val    =  first_test - 1 year .. first_test - 1 day
  test   =  first_test .. 2025-01-31
"""
from __future__ import annotations

from datetime import date, timedelta

FIRST_TEST = {"columbus": "2024-03-12", "phoenix": "2024-01-15", "dfw": "2024-03-12",
              "cairo": "2024-03-12", "paris": "2024-01-19", "xian": "2024-01-03"}
WINDOW_START = "2012-01-19"
TEST_END = "2025-01-31"
EXCLUDE = {"2024-07-24"}                       # Suomi NPP anomaly


def windows(city: str) -> dict:
    ft = date.fromisoformat(FIRST_TEST[city])
    val_start = ft.replace(year=ft.year - 1)
    return {"train": (WINDOW_START, (val_start - timedelta(days=1)).isoformat()),
            "val": (val_start.isoformat(), (ft - timedelta(days=1)).isoformat()),
            "test": (ft.isoformat(), TEST_END)}


def split_of(city: str, d: str):
    for s, (lo, hi) in windows(city).items():
        if lo <= d <= hi:
            return s
    return None


if __name__ == "__main__":
    for c in FIRST_TEST:
        print(c, windows(c))
