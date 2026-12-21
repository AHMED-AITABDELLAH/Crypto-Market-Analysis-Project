import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.targets.volatility import (
    TARGET_COLUMN,
    TARGET_END_COLUMN,
    VOLATILITY_HORIZON_MINUTES,
    build_volatility_dataset,
    chronological_split,
    select_model_features,
)
from ml.evaluation.volatility_evaluation import regression_metrics
from ml.volatility.xgboost.trainer import (
    MODEL_NAME,
    train_volatility_regressor,
)


def _prices(count=600):
    timestamps = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    increments = 0.0004 * np.sin(np.arange(count) / 5) + 0.00015 * np.cos(np.arange(count) / 13)
    closes = 100.0 * np.cumprod(1.0 + increments)
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "open_time": timestamps,
            "close_price": closes,
            "is_closed": True,
        }
    )


def _features(candles):
    features = candles.loc[:, ["symbol", "interval", "open_time"]].copy()
    features["feature_set_version"] = FEATURE_SET_VERSION
    features["feature_ready"] = True
    for index, name in enumerate(MODEL_FEATURES):
        features[name] = 0.1 + index / 100.0 + np.arange(len(features)) / 10000.0
    features["future_close_price"] = 1e9
    features[TARGET_COLUMN] = -1.0
    return features


def test_target_is_sample_std_of_next_15_simple_returns_and_aligns_to_anchor():
    candles = _prices(40)
    features = _features(candles)
    result = build_volatility_dataset(features, candles)

    anchor = 7
    expected_returns = [
        candles.loc[anchor + step, "close_price"] / candles.loc[anchor + step - 1, "close_price"] - 1
        for step in range(1, VOLATILITY_HORIZON_MINUTES + 1)
    ]
    target_row = result.loc[result["open_time"] == candles.loc[anchor, "open_time"]].iloc[0]
    assert target_row[TARGET_COLUMN] == pytest.approx(np.std(expected_returns, ddof=1))
    assert target_row[TARGET_END_COLUMN] == candles.loc[
        anchor + VOLATILITY_HORIZON_MINUTES, "open_time"
    ]


def test_incomplete_future_window_and_gap_do_not_get_labels():
    candles = _prices(50).drop(index=20).reset_index(drop=True)
    features = _features(candles)
    result = build_volatility_dataset(features, candles)

    expected_gap_window = pd.Timestamp("2026-01-01 00:05", tz="UTC")
    assert expected_gap_window not in set(result["open_time"])
    assert (result["open_time"] + pd.Timedelta(minutes=VOLATILITY_HORIZON_MINUTES)).isin(
        result[TARGET_END_COLUMN]
    ).all()
    assert result["open_time"].max() < candles["open_time"].max()


def test_only_ready_v1_model_features_are_returned_as_inputs():
    candles = _prices(50)
    features = _features(candles)
    features.loc[0, "feature_ready"] = False
    features.loc[1, "feature_set_version"] = "v2"
    result = build_volatility_dataset(features, candles)
    matrix = select_model_features(result)

    assert list(matrix.columns) == MODEL_FEATURES
    assert TARGET_COLUMN not in matrix.columns
    assert "future_close_price" not in matrix.columns
    assert "open_time" not in matrix.columns
    assert "feature_ready" not in matrix.columns


def test_chronological_split_purges_windows_across_train_and_validation_boundaries():
    candles = _prices()
    dataset = build_volatility_dataset(_features(candles), candles)
    split = chronological_split(dataset)

    assert split.train["open_time"].max() < split.validation["open_time"].min()
    assert split.validation["open_time"].max() < split.test["open_time"].min()
    assert (split.train[TARGET_END_COLUMN] < split.train_validation_cutoff).all()
    assert (split.validation[TARGET_END_COLUMN] < split.validation_test_cutoff).all()
    assert (split.test["open_time"] >= split.validation_test_cutoff).all()
    assert split.embargo_minutes == VOLATILITY_HORIZON_MINUTES


def test_regression_metrics_include_mae_rmse_and_r2_in_target_scale():
    metrics = regression_metrics(np.array([0.1, 0.2, 0.3]), np.array([0.1, 0.1, 0.4]))

    assert metrics["mae"] == pytest.approx(1 / 15)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.02 / 3))
    assert metrics["r2"] == pytest.approx(0.0)


def test_training_uses_only_model_features_and_logs_model_baseline_and_lineage(monkeypatch):
    candles = _prices()
    split = chronological_split(build_volatility_dataset(_features(candles), candles))
    logged = {"params": {}, "metrics": {}, "tags": {}, "artifacts": []}

    class FakeDMatrix:
        def __init__(self, data, label=None, feature_names=None):
            self.data = data
            self.label = label
            self.feature_names = feature_names

    class FakeBooster:
        best_iteration = 3

        def predict(self, matrix, iteration_range):
            assert iteration_range == (0, 4)
            return np.full(len(matrix.data), 0.001)

        def save_model(self, filename):
            from pathlib import Path

            Path(filename).write_text("mock xgboost model", encoding="utf-8")

    def fake_train(**kwargs):
        assert kwargs["dtrain"].feature_names == MODEL_FEATURES
        assert list(kwargs["dtrain"].data.columns) == MODEL_FEATURES
        assert kwargs["dtrain"].label is not None
        assert kwargs["evals"][0][1] == "validation"
        return FakeBooster()

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    fake_xgboost = ModuleType("xgboost")
    fake_xgboost.__version__ = "mock-version"
    fake_xgboost.DMatrix = FakeDMatrix
    fake_xgboost.train = fake_train

    fake_mlflow = ModuleType("mlflow")
    fake_mlflow.__version__ = "mock-version"
    fake_mlflow.set_tracking_uri = lambda uri: logged.update(tracking_uri=uri)
    fake_mlflow.set_experiment = lambda name: logged.update(experiment=name)
    fake_mlflow.start_run = lambda run_name: FakeRun()
    fake_mlflow.log_params = lambda params: logged["params"].update(params)
    fake_mlflow.log_metrics = lambda metrics: logged["metrics"].update(metrics)
    fake_mlflow.set_tags = lambda tags: logged["tags"].update(tags)
    fake_mlflow.log_artifact = lambda path, artifact_path: logged["artifacts"].append(
        (artifact_path, path)
    )
    fake_mlflow.active_run = lambda: SimpleNamespace(info=SimpleNamespace(run_id="mock-run"))
    fake_mlflow.xgboost = SimpleNamespace(
        log_model=lambda **kwargs: SimpleNamespace(registered_model_version="1")
    )
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgboost)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    predictions = []
    result = train_volatility_regressor(
        split,
        tracking_uri="sqlite:///mock.db",
        prediction_writer=lambda records: predictions.extend(records) or len(records),
    )

    assert result.model_name == MODEL_NAME
    assert result.mlflow_run_id == "mock-run"
    assert result.registered_model_version == "1"
    assert result.persisted_prediction_rows == len(split.test)
    assert len(predictions) == len(split.test)
    assert {record["scoring_context"] for record in predictions} == {"historical_test"}
    assert {record["open_time"] for record in predictions} == {
        value.to_pydatetime() for value in split.test["open_time"]
    }
    assert "test_xgb_mae" in result.metrics
    assert "test_persistence_mae" in result.metrics
    assert logged["params"]["horizon_minutes"] == VOLATILITY_HORIZON_MINUTES
    assert logged["params"]["feature_set_version"] == FEATURE_SET_VERSION
    assert logged["params"]["num_boost_round"] == 500
    assert logged["params"]["early_stopping_rounds"] == 30
    assert logged["tags"]["task"] == "volatility_regression"
    assert {artifact_path for artifact_path, _ in logged["artifacts"]} == {"model", "metadata"}
