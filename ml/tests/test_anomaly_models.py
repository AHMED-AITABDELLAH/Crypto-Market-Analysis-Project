import numpy as np
import pandas as pd
import pytest

from ml.models.anomaly.isolation_forest.model import _jaccard, _time_split
from ml.models.anomaly.rule_based.model import RuleConfig, score_rule_anomalies
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.models.volatility.robustness import _test_windows
from ml.models.anomaly import realtime as realtime_scoring


def _candles(count=500):
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    increments = 0.0004 * np.sin(np.arange(count) / 5) + 0.00015 * np.cos(np.arange(count) / 13)
    closes = 100.0 * np.cumprod(1.0 + increments)
    return pd.DataFrame({
        "symbol": "BTCUSDT",
        "interval": "1m",
        "open_time": timestamps,
        "close_price": closes,
        "is_closed": True,
    })


def _features(candles):
    features = candles[["symbol", "interval", "open_time"]].copy()
    features["feature_set_version"] = FEATURE_SET_VERSION
    features["feature_ready"] = True
    for index, name in enumerate(MODEL_FEATURES):
        features[name] = 0.1 + index / 100.0 + np.arange(len(features)) / 10000.0
    return features


def test_rule_detector_uses_prior_volume_and_return_windows_only():
    count = 80
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    volume = np.full(count, 10.0)
    volume[60] = 100.0
    returns = 0.0001 * np.sin(np.arange(count))
    returns[61] = 0.01
    features = pd.DataFrame({
        "symbol": "BTCUSDT",
        "interval": "1m",
        "open_time": timestamps,
        "feature_set_version": "v1",
        "segment_id": 1,
        "volume": volume,
        "return_1m": returns,
    })

    anomalies = score_rule_anomalies(
        features,
        RuleConfig(lookback_candles=20, min_history_candles=10),
    )
    anomaly_times = set(anomalies["open_time"])
    assert timestamps[60] in anomaly_times
    assert timestamps[61] in anomaly_times
    assert (anomalies["anomaly_score"] >= 1).all()
    assert "high_volume_ratio" in anomalies.loc[
        anomalies["open_time"] == timestamps[60], "reason"
    ].iloc[0]


def test_rule_configuration_rejects_invalid_windows():
    with pytest.raises(ValueError):
        RuleConfig(lookback_candles=10, min_history_candles=11)


def test_rolling_evaluation_windows_are_ordered_and_non_overlapping():
    frame = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=12, freq="min", tz="UTC"),
        "value": np.arange(12),
    })
    windows = _test_windows(frame, count=3)
    assert [name for name, _ in windows] == ["window_1", "window_2", "window_3"]
    assert [len(rows) for _, rows in windows] == [4, 4, 4]
    assert windows[0][1]["open_time"].max() < windows[1][1]["open_time"].min()
    assert windows[1][1]["open_time"].max() < windows[2][1]["open_time"].min()


def test_isolation_forest_partitions_are_chronological_and_overlap_is_jaccard():
    frame = _features(_candles(100))
    train, validation, test, train_cutoff, validation_cutoff = _time_split(frame)
    assert train["open_time"].max() < train_cutoff
    assert validation["open_time"].min() >= train_cutoff
    assert validation["open_time"].max() < validation_cutoff
    assert test["open_time"].min() >= validation_cutoff
    assert _jaccard({("BTCUSDT", pd.Timestamp("2026-01-01T00:00Z"))}, set()) == 0
    assert _jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)


def test_realtime_scorer_writes_rule_anomalies_with_live_lineage(monkeypatch):
    count = 40
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    volume = np.full(count, 10.0)
    volume[-1] = 100.0
    features = pd.DataFrame({
        "symbol": "BTCUSDT",
        "interval": "1m",
        "open_time": timestamps,
        "feature_set_version": "v1",
        "segment_id": 1,
        "feature_ready": True,
        "volume": volume,
        "return_1m": np.full(count, 0.0001),
    })
    written = []
    monkeypatch.setattr(realtime_scoring, "load_ready_anomaly_features", lambda **kwargs: features)
    monkeypatch.setattr(
        realtime_scoring,
        "write_market_anomalies",
        lambda rows: written.extend(rows) or len(rows),
    )
    monkeypatch.delenv("ANOMALY_ISOLATION_FOREST_MODEL_VERSION", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    result = realtime_scoring.score_anomaly_keys(
        [{"symbol": "BTCUSDT", "interval": "1m", "open_time": timestamps[-1].isoformat()}],
        scoring_context="live",
        config=RuleConfig(lookback_candles=20, min_history_candles=10),
    )

    assert result["rule_anomalies"] == 1
    assert result["persisted_anomalies"] == 1
    assert written[0]["scoring_context"] == "live"
    assert written[0]["model_name"] == "rule_based_market_anomaly"
