"""Approved volatility target and chronological split contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.config import TRAIN_RATIO, VAL_RATIO
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES

VOLATILITY_HORIZON_MINUTES = 15
TARGET_COLUMN = "target_future_realized_volatility"
TARGET_END_COLUMN = "target_end_time"
TARGET_DEFINITION = (
    "sample standard deviation (ddof=1) of the next 15 one-minute fractional "
    "close-to-close returns; unannualized decimal units"
)
KEY_COLUMNS = ["symbol", "interval", "open_time"]


@dataclass(frozen=True)
class ChronologicalSplit:
    """Time-ordered partitions with label windows purged at split boundaries."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_validation_cutoff: pd.Timestamp
    validation_test_cutoff: pd.Timestamp
    embargo_minutes: int


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")


def _normalize_keys(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["symbol"] = normalized["symbol"].astype(str).str.upper()
    normalized["interval"] = normalized["interval"].astype(str)
    normalized["open_time"] = pd.to_datetime(normalized["open_time"], utc=True)
    if normalized[KEY_COLUMNS].isna().any().any():
        raise ValueError(f"{name} contains null candle keys")
    if not normalized["interval"].eq("1m").all():
        raise ValueError(f"{name} must contain only 1m candles")
    if normalized.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{name} contains duplicate candle keys")
    return normalized


def build_volatility_dataset(
    feature_rows: pd.DataFrame,
    silver_candles: pd.DataFrame,
) -> pd.DataFrame:
    """Align the approved future-volatility label to each eligible feature row.

    A row at candle ``t`` receives the sample standard deviation of returns
    ``close(t+j) / close(t+j-1) - 1`` for ``j=1..15``. The 15 future candles
    must all be closed and consecutive one-minute candles. Labels remain a
    separate output column and are never selected as model inputs.
    """
    feature_required = {
        *KEY_COLUMNS, "feature_set_version", "feature_ready", *MODEL_FEATURES,
    }
    candle_required = {*KEY_COLUMNS, "close_price", "is_closed"}
    _require_columns(feature_rows, feature_required, "feature_rows")
    _require_columns(silver_candles, candle_required, "silver_candles")

    features = _normalize_keys(feature_rows, "feature_rows")
    features = features.loc[
        features["feature_ready"].eq(True)
        & features["feature_set_version"].eq(FEATURE_SET_VERSION)
    ].copy()
    feature_output_columns = [
        *KEY_COLUMNS, "feature_set_version", "feature_ready", *MODEL_FEATURES,
    ]
    features = features.loc[:, feature_output_columns]
    if features.empty:
        return pd.DataFrame(columns=[*feature_output_columns, TARGET_END_COLUMN, TARGET_COLUMN])

    feature_values = features[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
        raise ValueError("feature_ready v1 rows must contain only finite MODEL_FEATURES")
    features.loc[:, MODEL_FEATURES] = feature_values

    candles = _normalize_keys(silver_candles, "silver_candles")
    candles = candles.loc[candles["is_closed"].eq(True), [*KEY_COLUMNS, "close_price"]].copy()
    candles["close_price"] = pd.to_numeric(candles["close_price"], errors="coerce")
    if not np.isfinite(candles["close_price"].to_numpy(dtype=float)).all():
        raise ValueError("closed Silver candles must have finite close prices")
    if (candles["close_price"] <= 0).any():
        raise ValueError("closed Silver candles must have positive close prices")

    label_parts: list[pd.DataFrame] = []
    horizon = VOLATILITY_HORIZON_MINUTES
    for _, symbol_candles in candles.groupby("symbol", sort=False):
        symbol_candles = symbol_candles.sort_values("open_time", kind="mergesort").reset_index(drop=True)
        times = symbol_candles["open_time"]
        closes = symbol_candles["close_price"].to_numpy(dtype=float)

        one_minute_returns = np.full(len(symbol_candles), np.nan, dtype=float)
        one_minute_returns[1:] = closes[1:] / closes[:-1] - 1.0
        future_returns = np.column_stack(
            [pd.Series(one_minute_returns).shift(-step).to_numpy() for step in range(1, horizon + 1)]
        )
        future_open_time = times.shift(-horizon)
        uninterrupted = future_open_time.sub(times).eq(pd.Timedelta(minutes=horizon))
        complete = uninterrupted.to_numpy() & np.isfinite(future_returns).all(axis=1)
        if not complete.any():
            continue

        label_parts.append(
            pd.DataFrame(
                {
                    "symbol": symbol_candles.loc[complete, "symbol"].to_numpy(),
                    "interval": symbol_candles.loc[complete, "interval"].to_numpy(),
                    "open_time": times.loc[complete].to_numpy(),
                    TARGET_END_COLUMN: (times.loc[complete] + pd.Timedelta(minutes=horizon)).to_numpy(),
                    TARGET_COLUMN: np.std(future_returns[complete], axis=1, ddof=1),
                }
            )
        )

    if not label_parts:
        return pd.DataFrame(columns=[*feature_output_columns, TARGET_END_COLUMN, TARGET_COLUMN])
    labels = pd.concat(label_parts, ignore_index=True)
    result = features.merge(labels, on=KEY_COLUMNS, how="inner", validate="one_to_one")
    return result.sort_values(KEY_COLUMNS, kind="mergesort").reset_index(drop=True)


def select_model_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Return precisely MODEL_FEATURES in their declared order."""
    _require_columns(dataset, set(MODEL_FEATURES), "dataset")
    matrix = dataset.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("model input contains a non-finite MODEL_FEATURES value")
    return matrix


def chronological_split(
    dataset: pd.DataFrame,
    *,
    train_fraction: float = TRAIN_RATIO,
    validation_fraction: float = VAL_RATIO,
) -> ChronologicalSplit:
    """Split in timestamp order and purge targets crossing each split boundary."""
    _require_columns(dataset, {*KEY_COLUMNS, TARGET_END_COLUMN, TARGET_COLUMN}, "dataset")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("train and validation fractions must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must leave a non-empty test fraction")
    if dataset.empty:
        raise ValueError("cannot split an empty supervised dataset")

    frame = dataset.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame[TARGET_END_COLUMN] = pd.to_datetime(frame[TARGET_END_COLUMN], utc=True)
    timestamps = pd.DatetimeIndex(frame["open_time"].drop_duplicates().sort_values())
    train_index = int(len(timestamps) * train_fraction)
    validation_index = int(len(timestamps) * (train_fraction + validation_fraction))
    if train_index < 1 or validation_index <= train_index or validation_index >= len(timestamps):
        raise ValueError("not enough distinct timestamps for non-empty chronological partitions")

    train_validation_cutoff = timestamps[train_index]
    validation_test_cutoff = timestamps[validation_index]
    before_train_boundary = frame["open_time"] < train_validation_cutoff
    in_validation = frame["open_time"].ge(train_validation_cutoff) & frame["open_time"].lt(
        validation_test_cutoff
    )
    in_test = frame["open_time"].ge(validation_test_cutoff)

    train = frame.loc[
        before_train_boundary & frame[TARGET_END_COLUMN].lt(train_validation_cutoff)
    ].copy()
    validation = frame.loc[
        in_validation & frame[TARGET_END_COLUMN].lt(validation_test_cutoff)
    ].copy()
    test = frame.loc[in_test].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("purging future-label windows left an empty partition")

    return ChronologicalSplit(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
        train_validation_cutoff=train_validation_cutoff,
        validation_test_cutoff=validation_test_cutoff,
        embargo_minutes=VOLATILITY_HORIZON_MINUTES,
    )
