"""Direction dataset construction and purged chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.models.direction.target import HORIZON_MINUTES, make_direction_labels

KEYS = ["symbol", "interval", "open_time"]


def build_direction_dataset(features: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    """Join only feature-ready inputs to valid future direction labels."""
    required = {*KEYS, "feature_set_version", "feature_ready", *MODEL_FEATURES}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Gold features missing columns: {', '.join(sorted(missing))}")
    eligible = features.loc[
        features["feature_ready"].eq(True)
        & features["feature_set_version"].eq(FEATURE_SET_VERSION)
    ].copy()
    eligible["open_time"] = pd.to_datetime(eligible["open_time"], utc=True)
    matrix = eligible.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("feature-ready direction rows contain missing model features")
    eligible.loc[:, MODEL_FEATURES] = matrix
    labels = make_direction_labels(candles)
    dataset = eligible.merge(
        labels[KEYS + ["target_end_time", "target_return", "target"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    if dataset.empty:
        raise ValueError("no complete direction labels match eligible Gold feature rows")
    return dataset.sort_values(KEYS, kind="mergesort").reset_index(drop=True)


def split_direction_dataset(
    dataset: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Split globally by time and purge labels whose future window crosses a boundary."""
    if dataset.empty:
        raise ValueError("cannot split an empty direction dataset")
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("split fractions must leave non-empty train, validation, and test parts")
    frame = dataset.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["target_end_time"] = pd.to_datetime(frame["target_end_time"], utc=True)
    times = pd.DatetimeIndex(frame["open_time"].drop_duplicates().sort_values())
    train_index = int(len(times) * train_fraction)
    validation_index = int(len(times) * (train_fraction + validation_fraction))
    if train_index < 1 or validation_index <= train_index or validation_index >= len(times):
        raise ValueError("not enough distinct timestamps for three chronological partitions")
    train_cutoff, test_cutoff = times[train_index], times[validation_index]
    train = frame.loc[
        frame["open_time"].lt(train_cutoff)
        & frame["target_end_time"].lt(train_cutoff)
    ].copy()
    validation = frame.loc[
        frame["open_time"].ge(train_cutoff)
        & frame["open_time"].lt(test_cutoff)
        & frame["target_end_time"].lt(test_cutoff)
    ].copy()
    test = frame.loc[frame["open_time"].ge(test_cutoff)].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("purging direction label windows left an empty partition")
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
        train_cutoff,
        test_cutoff,
    )


def select_direction_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return exactly the shared feature order, with finite numeric values."""
    result = frame.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("direction model input contains missing values")
    return result
