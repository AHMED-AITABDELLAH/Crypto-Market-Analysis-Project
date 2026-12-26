"""Shared, past-only feature engineering for closed 1-minute candles."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

FEATURE_SET_VERSION = "v1"

LEVEL_COLUMNS = [
    "SMA_5",
    "SMA_20",
    "EMA_9",
    "EMA_21",
    "MACD",
    "MACD_signal",
    "ATR_14",
    "volume_SMA_20",
]

MODEL_FEATURES = [
    "return_1m", "return_5m", "return_15m", "return_60m",
    "price_to_SMA_20", "EMA_9_to_EMA_21", "RSI_14",
    "MACD_pct", "MACD_signal_pct",
    "realized_vol_5m", "realized_vol_15m", "realized_vol_60m",
    "ATR_14_pct", "volume_change", "volume_zscore",
    "high_low_range", "body_size", "candle_dir", "upper_wick", "lower_wick",
    "bollinger_width", "bollinger_position",
]

INPUT_COLUMNS = [
    "symbol", "interval", "open_time", "close_time", "open_price",
    "high_price", "low_price", "close_price", "volume", "is_closed",
]


def _validate_interval(frame: pd.DataFrame) -> None:
    if "interval" not in frame.columns:
        raise ValueError("Input data must contain an interval column")
    intervals = frame["interval"].dropna().astype(str).unique()
    if len(intervals) and any(value != "1m" for value in intervals):
        raise ValueError("Feature set v1 supports only the 1m interval")


def _normalize_candles(candles: pd.DataFrame) -> pd.DataFrame:
    missing = set(INPUT_COLUMNS).difference(candles.columns)
    if missing:
        raise ValueError(f"Missing required candle columns: {', '.join(sorted(missing))}")
    frame = candles.loc[:, INPUT_COLUMNS].copy()
    _validate_interval(frame)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    for column in ("open_price", "high_price", "low_price", "close_price", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.loc[frame["is_closed"].eq(True)].copy()
    frame = frame.sort_values(["symbol", "open_time"], kind="mergesort")
    frame = frame.drop_duplicates(["symbol", "open_time"], keep="last").reset_index(drop=True)
    return frame


def load_closed_candles(symbols: Sequence[str] | None = None) -> pd.DataFrame:
    """Load closed 1m candles from silver.candles using DATABASE_URL."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set to load candles from PostgreSQL")

    from sqlalchemy import create_engine, text

    query = """SELECT symbol, interval, open_time, close_time, open_price,
                      high_price, low_price, close_price, volume, is_closed
               FROM silver.candles
               WHERE is_closed = TRUE AND interval = '1m'"""
    params: dict[str, object] = {}
    if symbols:
        query += " AND symbol = ANY(:symbols)"
        params["symbols"] = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
    query += " ORDER BY symbol, open_time"

    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            frame = pd.read_sql(text(query), connection, params=params)
    finally:
        engine.dispose()
    return _normalize_candles(frame)


def _wilder_smooth(values: pd.Series, period: int) -> pd.Series:
    """Wilder moving average seeded by the first simple period average."""
    array = values.to_numpy(dtype=float)
    smoothed = np.full(len(array), np.nan)
    valid = np.flatnonzero(np.isfinite(array))
    if len(valid) < period:
        return pd.Series(smoothed, index=values.index)
    first = int(valid[0])
    seed = first + period - 1
    smoothed[seed] = array[first : seed + 1].mean()
    for index in range(seed + 1, len(array)):
        if np.isfinite(array[index]):
            smoothed[index] = (smoothed[index - 1] * (period - 1) + array[index]) / period
    return pd.Series(smoothed, index=values.index)


def _rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = _wilder_smooth(gain, period)
    avg_loss = _wilder_smooth(loss, period)
    relative_strength = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + relative_strength)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return rsi


def _engineer_segment(segment: pd.DataFrame) -> pd.DataFrame:
    result = segment.copy()
    close = result["close_price"]
    open_price = result["open_price"]
    high = result["high_price"]
    low = result["low_price"]
    volume = result["volume"]

    for period in (1, 5, 15, 60):
        result[f"return_{period}m"] = close.pct_change(periods=period, fill_method=None)

    result["SMA_5"] = close.rolling(5, min_periods=5).mean()
    result["SMA_20"] = close.rolling(20, min_periods=20).mean()
    result["EMA_9"] = close.ewm(span=9, min_periods=9, adjust=False).mean()
    result["EMA_21"] = close.ewm(span=21, min_periods=21, adjust=False).mean()
    result["price_to_SMA_20"] = close / result["SMA_20"] - 1
    result["EMA_9_to_EMA_21"] = result["EMA_9"] / result["EMA_21"] - 1

    ema_12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    result["MACD"] = ema_12 - ema_26
    result["MACD_signal"] = result["MACD"].ewm(
        span=9, min_periods=9, adjust=False
    ).mean()
    result["MACD_pct"] = result["MACD"] / close
    result["MACD_signal_pct"] = result["MACD_signal"] / close
    result["RSI_14"] = _rsi_wilder(close)

    one_minute_return = result["return_1m"]
    for period in (5, 15, 60):
        result[f"realized_vol_{period}m"] = one_minute_return.rolling(
            period, min_periods=period
        ).std(ddof=1)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    result["ATR_14"] = _wilder_smooth(true_range, 14)
    result["ATR_14_pct"] = result["ATR_14"] / close

    result["volume_change"] = volume.pct_change(fill_method=None)
    result["volume_SMA_20"] = volume.rolling(20, min_periods=20).mean()
    volume_mean = volume.rolling(20, min_periods=20).mean()
    volume_std = volume.rolling(20, min_periods=20).std(ddof=1)
    result["volume_zscore"] = (volume - volume_mean) / volume_std

    result["high_low_range"] = (high - low) / close
    result["body_size"] = (close - open_price) / close
    result["candle_dir"] = np.sign(close - open_price)
    result["upper_wick"] = (high - pd.concat([open_price, close], axis=1).max(axis=1)) / close
    result["lower_wick"] = (pd.concat([open_price, close], axis=1).min(axis=1) - low) / close

    band_mid = close.rolling(20, min_periods=20).mean()
    band_std = close.rolling(20, min_periods=20).std(ddof=1)
    band_upper = band_mid + 2 * band_std
    band_lower = band_mid - 2 * band_std
    band_width = band_upper - band_lower
    result["bollinger_width"] = band_width / band_mid
    result["bollinger_position"] = (close - band_lower) / band_width
    result["bollinger_position"] = result["bollinger_position"].where(band_width.ne(0))
    return result


def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Build feature set v1. Missing minute gaps split rolling-history segments."""
    frame = _normalize_candles(candles)
    if frame.empty:
        for column in MODEL_FEATURES + LEVEL_COLUMNS:
            frame[column] = pd.Series(dtype="float64")
        frame["segment_id"] = pd.Series(dtype="int64")
        frame["gap_before_min"] = pd.Series(dtype="float64")
        frame["feature_ready"] = pd.Series(dtype="bool")
        frame["feature_set_version"] = pd.Series(dtype="object")
        return frame

    frames: list[pd.DataFrame] = []
    for _, symbol_frame in frame.groupby("symbol", sort=False):
        gaps = symbol_frame["open_time"].diff().dt.total_seconds().div(60)
        new_segment = gaps.ne(1.0)
        new_segment.iloc[0] = True
        symbol_frame = symbol_frame.copy()
        symbol_frame["gap_before_min"] = gaps.where(gaps.ne(1.0))
        symbol_frame["segment_id"] = new_segment.cumsum().astype("int64")
        for _, segment in symbol_frame.groupby("segment_id", sort=False):
            frames.append(_engineer_segment(segment))

    result = pd.concat(frames, ignore_index=True).sort_values(
        ["symbol", "open_time"], kind="mergesort"
    ).reset_index(drop=True)
    model_values = result[MODEL_FEATURES].to_numpy(dtype=float)
    result["feature_ready"] = np.isfinite(model_values).all(axis=1)
    result["feature_set_version"] = FEATURE_SET_VERSION
    return result


def demo_candles() -> pd.DataFrame:
    """Return deterministic synthetic closed candles for the CLI demo."""
    count = 180
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    close = 100 + np.arange(count, dtype=float) * 0.05 + np.sin(np.arange(count) / 8)
    open_price = np.r_[close[0] - 0.02, close[:-1]]
    high = np.maximum(open_price, close) + 0.1
    low = np.minimum(open_price, close) - 0.1
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT", "interval": "1m", "open_time": timestamps,
            "close_time": timestamps + pd.Timedelta(minutes=1),
            "open_price": open_price, "high_price": high, "low_price": low,
            "close_price": close, "volume": 10 + np.arange(count) % 7,
            "is_closed": True,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Output Parquet file")
    parser.add_argument("--symbols", help="Comma-separated symbols to load from PostgreSQL")
    parser.add_argument("--demo", action="store_true", help="Use deterministic synthetic candles")
    args = parser.parse_args()

    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()] if args.symbols else None
    candles = demo_candles() if args.demo else load_closed_candles(symbols)
    features = build_features(candles)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    ready_count = int(features["feature_ready"].sum())
    print(
        f"feature_set_version={FEATURE_SET_VERSION} rows={len(features)} "
        f"feature_ready={ready_count} symbols={features['symbol'].nunique()} "
        f"output={output_path}"
    )


if __name__ == "__main__":
    main()
