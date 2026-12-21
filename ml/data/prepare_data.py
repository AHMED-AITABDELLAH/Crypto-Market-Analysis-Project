"""Common validation and chronological train/validation/test splitting."""

from __future__ import annotations

import pandas as pd

from ml.config import TRAIN_RATIO, VAL_RATIO
from ml.features.feature_engineering import MODEL_FEATURES


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required = {"symbol", "open_time", "close_price", *MODEL_FEATURES}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Market feature data is missing columns: {', '.join(missing)}")
    result = df.copy()
    result["open_time"] = pd.to_datetime(result["open_time"], utc=True)
    result = result.sort_values(["symbol", "open_time"], kind="mergesort")
    result = result.drop_duplicates(["symbol", "open_time"], keep="last")
    result = result.dropna(subset=["close_price", *MODEL_FEATURES])
    return result.reset_index(drop=True)


def split_chronological(df: pd.DataFrame, purge: int = 0):
    """Split chronologically per symbol, removing `purge` rows at boundaries."""
    if purge < 0:
        raise ValueError("purge must be non-negative")
    splits = {"train": [], "val": [], "test": []}
    for _, group in df.groupby("symbol", sort=False):
        n = len(group)
        train_end = int(n * TRAIN_RATIO)
        val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
        splits["train"].append(group.iloc[:max(0, train_end - purge)])
        splits["val"].append(group.iloc[min(n, train_end + purge):max(train_end + purge, val_end - purge)])
        splits["test"].append(group.iloc[min(n, val_end + purge):])
    return tuple(
        pd.concat(splits[name]).reset_index(drop=True) if splits[name]
        else df.iloc[:0].copy()
        for name in ("train", "val", "test")
    )
