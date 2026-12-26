"""Leakage-safe 15-minute direction labels used by both classifiers."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_MINUTES = 15
DEADBAND_RETURN = 0.001
CLASS_NAMES = ("DOWN", "SIDEWAYS", "UP")
CLASS_TO_INT = {name: index for index, name in enumerate(CLASS_NAMES)}


def make_direction_labels(candles: pd.DataFrame) -> pd.DataFrame:
    """Label each closed candle from the close exactly 15 consecutive minutes later."""
    required = {"symbol", "interval", "open_time", "close_price", "is_closed"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"candles missing columns: {', '.join(sorted(missing))}")
    frame = candles.loc[candles["is_closed"].eq(True)].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_price"] = pd.to_numeric(frame["close_price"], errors="coerce")
    frame = frame.sort_values(["symbol", "open_time"], kind="mergesort")
    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby("symbol", sort=False):
        group = group.reset_index(drop=True)
        times = group["open_time"]
        closes = group["close_price"]
        complete = closes.gt(0) & closes.shift(-HORIZON_MINUTES).gt(0)
        complete &= np.isfinite(closes) & np.isfinite(closes.shift(-HORIZON_MINUTES))
        for step in range(1, HORIZON_MINUTES + 1):
            complete &= times.shift(-step).eq(times + pd.Timedelta(minutes=step))
        future_return = closes.shift(-HORIZON_MINUTES) / closes - 1.0
        complete &= np.isfinite(future_return)
        labelled = group.loc[complete, ["symbol", "interval", "open_time"]].copy()
        labelled["target_end_time"] = labelled["open_time"] + pd.Timedelta(minutes=HORIZON_MINUTES)
        selected_return = future_return.loc[complete]
        label = np.where(
            selected_return <= -DEADBAND_RETURN,
            CLASS_TO_INT["DOWN"],
            np.where(
                selected_return >= DEADBAND_RETURN,
                CLASS_TO_INT["UP"],
                CLASS_TO_INT["SIDEWAYS"],
            ),
        )
        labelled["target_return"] = selected_return.to_numpy(dtype=float)
        labelled["target"] = label.astype(int)
        parts.append(labelled)
    if not parts:
        return pd.DataFrame(columns=["symbol", "interval", "open_time", "target_end_time", "target_return", "target"])
    return pd.concat(parts, ignore_index=True).sort_values(
        ["symbol", "open_time"], kind="mergesort"
    ).reset_index(drop=True)
