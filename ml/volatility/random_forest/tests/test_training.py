import sys
from pathlib import Path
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
from ml.volatility.random_forest.trainer import (
    EXPERIMENT_NAME,
    MODEL_NAME,
    RandomForestConfig,
    train_random_forest_volatility,
)


def _candles(count: int = 600) -> pd.DataFrame:
    times = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    returns = 0.0004 * np.sin(np.arange(count) / 5) + 0.00015 * np.cos(np.arange(count) / 13)
    closes = 100.0 * np.cumprod(1.0 + returns)
    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "open_time": times,
            "close_price": closes,
            "is_closed": True,
        }
    )


def _features(candles: pd.DataFrame) -> pd.DataFrame:
    frame = candles.loc[:, ["symbol", "interval", "open_time"]].copy()
    frame["feature_set_version"] = FEATURE_SET_VERSION
    frame["feature_ready"] = True
    row_index = np.arange(len(frame), dtype=float)
    for index, name in enumerate(MODEL_FEATURES):
        frame[name] = 0.01 * (index + 1) + np.sin(row_index / (index + 3)) * 0.001
    frame["unrelated_future_value"] = 1e9
    return frame


def _split():
    candles = _candles()
    dataset = build_volatility_dataset(_features(candles), candles)
    return chronological_split(dataset)


def test_random_forest_uses_same_ready_v1_target_features_and_purged_split():
    candles = _candles()
    dataset = build_volatility_dataset(_features(candles), candles)
    split = chronological_split(dataset)

    assert dataset["feature_set_version"].eq("v1").all()
    assert TARGET_COLUMN in dataset.columns
    assert list(select_model_features(dataset).columns) == MODEL_FEATURES
    assert "unrelated_future_value" not in select_model_features(dataset).columns
    assert (split.train[TARGET_END_COLUMN] < split.train_validation_cutoff).all()
    assert (split.validation[TARGET_END_COLUMN] < split.validation_test_cutoff).all()
    assert split.embargo_minutes == VOLATILITY_HORIZON_MINUTES


def test_random_forest_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="n_estimators"):
        RandomForestConfig(n_estimators=0)
    with pytest.raises(ValueError, match="max_features"):
        RandomForestConfig(max_features=1.5)


def test_training_logs_candidate_metrics_and_mlflow_model_without_registration(monkeypatch):
    from sklearn.ensemble import RandomForestRegressor

    split = _split()
    logged = {"params": {}, "metrics": {}, "tags": {}, "artifacts": [], "model": None}

    class FakeRun:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def fake_log_model(**kwargs):
        logged["model"] = kwargs
        return SimpleNamespace(model_uri="runs:/mock-run/random_forest_model")

    fake_mlflow = ModuleType("mlflow")
    fake_mlflow.set_tracking_uri = lambda uri: logged.update(tracking_uri=uri)
    fake_mlflow.set_experiment = lambda name: logged.update(experiment=name)
    fake_mlflow.start_run = lambda run_name: logged.update(run_name=run_name) or FakeRun()
    fake_mlflow.log_params = lambda params: logged["params"].update(params)
    fake_mlflow.log_metrics = lambda metrics: logged["metrics"].update(metrics)
    fake_mlflow.set_tags = lambda tags: logged["tags"].update(tags)
    fake_mlflow.log_artifact = lambda path, artifact_path: logged["artifacts"].append(artifact_path)
    fake_mlflow.active_run = lambda: SimpleNamespace(info=SimpleNamespace(run_id="mock-run"))
    fake_mlflow.sklearn = SimpleNamespace(log_model=fake_log_model)
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)

    result = train_random_forest_volatility(
        split,
        tracking_uri="http://mlflow-test",
        config=RandomForestConfig(n_estimators=8, max_depth=5, n_jobs=1),
    )

    assert isinstance(logged["model"]["sk_model"], RandomForestRegressor)
    assert logged["model"]["name"] == "random_forest_model"
    assert "registered_model_name" not in logged["model"]
    assert list(logged["model"]["input_example"].columns) == MODEL_FEATURES
    assert logged["experiment"] == EXPERIMENT_NAME
    assert logged["run_name"] == "volatility-random-forest-15m"
    assert logged["tracking_uri"] == "http://mlflow-test"
    assert logged["tags"]["model_role"] == "candidate"
    assert logged["params"]["n_estimators"] == 8
    assert logged["params"]["random_state"] == 42
    assert logged["artifacts"] == ["metadata"]
    assert result.model_name == MODEL_NAME
    assert result.mlflow_run_id == "mock-run"
    assert result.model_uri == "runs:/mock-run/random_forest_model"
    assert result.train_rows == len(split.train)
    assert result.validation_rows == len(split.validation)
    assert result.test_rows == len(split.test)
    for partition in ("validation", "test"):
        for model in ("random_forest", "persistence"):
            for metric in ("mae", "rmse", "r2"):
                assert f"{partition}_{model}_{metric}" in result.metrics
                assert f"{partition}_{model}_{metric}" in logged["metrics"]


def test_mlflow_sklearn_model_bundle_round_trips(tmp_path):
    mlflow_sklearn = pytest.importorskip("mlflow.sklearn")
    from sklearn.ensemble import RandomForestRegressor

    split = _split()
    matrix = select_model_features(split.train)
    model = RandomForestRegressor(n_estimators=5, random_state=42, n_jobs=1)
    model.fit(matrix, split.train[TARGET_COLUMN].to_numpy(dtype=float))
    model_path = tmp_path / "random_forest_model"
    mlflow_sklearn.save_model(
        sk_model=model,
        path=str(model_path),
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )
    loaded_model = mlflow_sklearn.load_model(str(model_path))

    actual = model.predict(select_model_features(split.test).head(5))
    restored = loaded_model.predict(select_model_features(split.test).head(5))
    np.testing.assert_allclose(restored, actual)

