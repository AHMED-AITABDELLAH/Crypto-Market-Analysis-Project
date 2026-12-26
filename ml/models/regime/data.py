"""Shared past-only smoothed feature set and chronological split for regime models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features.feature_engineering import FEATURE_SET_VERSION

REGIME_FEATURES = ["regime_return", "regime_vol", "regime_momentum", "regime_volume"]
SMOOTH_WINDOW = 120


def build_regime_features(features: pd.DataFrame) -> pd.DataFrame:
    """Build the four ZIP-defined regime inputs from current Gold v1 features."""
    needed = {"symbol", "open_time", "feature_ready", "feature_set_version", "return_1m", "realized_vol_60m", "EMA_9_to_EMA_21", "volume_zscore"}
    missing = needed.difference(features.columns)
    if missing:
        raise ValueError(f"Gold features missing columns: {', '.join(sorted(missing))}")
    frame = features.loc[
        features["feature_ready"].eq(True)
        & features["feature_set_version"].eq(FEATURE_SET_VERSION)
    ].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame = frame.sort_values(["symbol", "open_time"], kind="mergesort")
    result = frame[["symbol", "interval", "open_time"]].copy()
    result["regime_return"] = frame.groupby("symbol", sort=False)["return_1m"].transform(
        lambda values: values.rolling(SMOOTH_WINDOW, min_periods=SMOOTH_WINDOW).mean()
    )
    result["regime_vol"] = frame["realized_vol_60m"].to_numpy()
    result["regime_momentum"] = frame.groupby("symbol", sort=False)["EMA_9_to_EMA_21"].transform(
        lambda values: values.rolling(SMOOTH_WINDOW, min_periods=SMOOTH_WINDOW).mean()
    )
    result["regime_volume"] = frame.groupby("symbol", sort=False)["volume_zscore"].transform(
        lambda values: values.rolling(SMOOTH_WINDOW, min_periods=SMOOTH_WINDOW).mean()
    )
    result[REGIME_FEATURES] = result[REGIME_FEATURES].apply(pd.to_numeric, errors="coerce")
    result[REGIME_FEATURES] = result[REGIME_FEATURES].replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=REGIME_FEATURES).reset_index(drop=True)
    if result.empty:
        raise ValueError("no rows remain after the 120-candle regime smoothing window")
    return result


def split_regime_dataset(
    dataset: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Split unsupervised rows chronologically at shared timestamp boundaries."""
    times = pd.DatetimeIndex(dataset["open_time"].drop_duplicates().sort_values())
    train_index = int(len(times) * train_fraction)
    validation_index = int(len(times) * (train_fraction + validation_fraction))
    if train_index < 1 or validation_index <= train_index or validation_index >= len(times):
        raise ValueError("not enough distinct timestamps for three regime partitions")
    train_cutoff, test_cutoff = times[train_index], times[validation_index]
    train = dataset.loc[dataset["open_time"].lt(train_cutoff)].copy()
    validation = dataset.loc[dataset["open_time"].ge(train_cutoff) & dataset["open_time"].lt(test_cutoff)].copy()
    test = dataset.loc[dataset["open_time"].ge(test_cutoff)].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("chronological regime split left an empty partition")
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True), train_cutoff, test_cutoff
