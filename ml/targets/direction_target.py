"""Future direction labels with an exact-time, gap-aware horizon."""

import numpy as np
import pandas as pd

from ml.config import DEADBAND_PCT, DIRECTION_CLASSES, HORIZON_MIN

CLASS_TO_INT = {name: i for i, name in enumerate(DIRECTION_CLASSES)}


def make_labels(df: pd.DataFrame) -> pd.Series:
    """Label rows only when their exact future candle exists.

    A missing one-minute candle inside the horizon makes the label unavailable
    instead of accidentally treating the next row as the future candle.
    """
    required = {"symbol", "open_time", "close_price"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"direction data is missing columns: {', '.join(sorted(missing))}")

    labels = pd.Series(np.nan, index=df.index, dtype="object")
    grouping = ["symbol"] + (["interval"] if "interval" in df.columns else [])
    for _, group in df.groupby(grouping, sort=False, dropna=False):
        ordered = group.assign(
            _open_time=pd.to_datetime(group["open_time"], utc=True),
            _close=pd.to_numeric(group["close_price"], errors="coerce"),
        ).sort_values("_open_time", kind="mergesort")
        if ordered["_open_time"].duplicated().any():
            raise ValueError("direction data contains duplicate symbol/interval candle times")

        close_by_time = pd.Series(ordered["_close"].to_numpy(), index=ordered["_open_time"])
        future_times = ordered["_open_time"] + pd.Timedelta(minutes=HORIZON_MIN)
        future_close = future_times.map(close_by_time).to_numpy(dtype=float)
        current_close = ordered["_close"].to_numpy(dtype=float)
        valid = np.isfinite(current_close) & (current_close > 0) & np.isfinite(future_close)
        future_return = np.full(len(ordered), np.nan, dtype=float)
        future_return[valid] = future_close[valid] / current_close[valid] - 1.0

        assigned = np.full(len(ordered), None, dtype=object)
        assigned[valid & (future_return <= -DEADBAND_PCT)] = "DOWN"
        assigned[valid & (np.abs(future_return) < DEADBAND_PCT)] = "SIDEWAYS"
        assigned[valid & (future_return >= DEADBAND_PCT)] = "UP"
        labels.loc[ordered.index] = pd.Series(assigned, index=ordered.index, dtype="object")
    return labels
