import numpy as np
import pandas as pd
import pytest

from ml.features.feature_engineering import MODEL_FEATURES, build_features, demo_candles


def candles(count=100, interval="1m"):
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    close = np.arange(count, dtype=float) + 100
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "interval": interval,
            "open_time": timestamps,
            "close_time": timestamps + pd.Timedelta(minutes=1),
            "open_price": close - 0.25,
            "high_price": close + 0.5,
            "low_price": close - 0.5,
            "close_price": close,
            "volume": np.arange(count, dtype=float) + 1,
            "is_closed": True,
        }
    )


def test_no_look_ahead_for_overlapping_rows():
    source = candles()
    full = build_features(source)
    cutoff = 73
    truncated = build_features(source.iloc[:cutoff])
    columns = MODEL_FEATURES + ["SMA_5", "MACD", "segment_id", "feature_ready"]
    pd.testing.assert_frame_equal(
        full.loc[: cutoff - 1, columns].reset_index(drop=True),
        truncated[columns].reset_index(drop=True),
        check_dtype=False,
    )


def test_output_is_sorted_before_features_are_returned():
    source = candles(35).sample(frac=1, random_state=7)
    features = build_features(source)
    assert features["open_time"].is_monotonic_increasing
    assert features.loc[4, "SMA_5"] == pytest.approx(np.mean([100, 101, 102, 103, 104]))


def test_insufficient_history_is_not_feature_ready():
    features = build_features(candles(30))
    assert not features["feature_ready"].any()


def test_gaps_split_segments_without_filling_minutes():
    source = candles(80).drop(index=[40, 41]).reset_index(drop=True)
    features = build_features(source)
    after_gap = features.loc[features["open_time"] == pd.Timestamp("2026-01-01 00:42", tz="UTC")].iloc[0]
    assert len(features) == 78
    assert features["open_time"].is_unique
    assert after_gap["segment_id"] == 2
    assert after_gap["gap_before_min"] == 3
    assert not features.loc[features["segment_id"] == 2, "feature_ready"].any()


def test_drops_open_candles():
    source = candles(40)
    source.loc[10, "is_closed"] = False
    features = build_features(source)
    assert len(features) == 39
    assert pd.Timestamp("2026-01-01 00:10", tz="UTC") not in set(features["open_time"])


def test_known_sma_and_simple_return():
    source = candles(30)
    features = build_features(source)
    assert features.loc[4, "SMA_5"] == pytest.approx(np.mean([100, 101, 102, 103, 104]))
    assert features.loc[1, "return_1m"] == pytest.approx(101 / 100 - 1)


def test_rsi_flat_is_fifty_and_bounded_and_flat_bollinger_position_is_nan():
    source = candles(80)
    source["open_price"] = 100
    source["high_price"] = 101
    source["low_price"] = 99
    source["close_price"] = 100
    features = build_features(source)
    assert (features["RSI_14"].dropna() == 50).all()
    assert features["RSI_14"].dropna().between(0, 100).all()
    assert features["bollinger_position"].isna().all()


def test_duplicates_keep_last_and_unsupported_interval_raises():
    source = candles(30)
    duplicate = source.iloc[[5]].copy()
    duplicate["close_price"] = 999
    features = build_features(pd.concat([source, duplicate], ignore_index=True))
    retained = features.loc[features["open_time"] == source.loc[5, "open_time"]]
    assert len(retained) == 1
    assert retained.iloc[0]["close_price"] == 999
    with pytest.raises(ValueError, match="only the 1m"):
        build_features(candles(30, interval="5m"))


def test_demo_builds_feature_columns():
    features = build_features(demo_candles())
    assert set(MODEL_FEATURES).issubset(features.columns)

