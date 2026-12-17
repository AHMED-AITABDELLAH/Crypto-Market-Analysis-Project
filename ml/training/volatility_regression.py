"""Train and evaluate the approved volatility XGBoost regressor."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.training.model_registry import log_registered_xgboost_model
from ml.targets.volatility import (
    TARGET_COLUMN,
    TARGET_DEFINITION,
    TARGET_END_COLUMN,
    VOLATILITY_HORIZON_MINUTES,
    ChronologicalSplit,
    select_model_features,
)

MODEL_NAME = "xgboost_volatility_regressor"
EXPERIMENT_NAME = "crypto-volatility-regression-xgboost-15m"
RANDOM_SEED = 42
BOOSTER_PARAMETERS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
    "max_depth": 4,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_SEED,
    "nthread": 1,
}
NUM_BOOST_ROUNDS = 500
EARLY_STOPPING_ROUNDS = 30


@dataclass(frozen=True)
class VolatilityTrainingResult:
    model_name: str
    mlflow_run_id: str
    registered_model_version: str | None
    best_iteration: int
    train_rows: int
    validation_rows: int
    test_rows: int
    metrics: dict[str, float]
    persisted_prediction_rows: int


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate scale-preserving regression metrics without extra dependencies."""
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual_values) == 0 or len(actual_values) != len(predicted_values):
        raise ValueError("actual and predicted arrays must have the same non-zero length")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("metrics require finite actual and predicted values")
    residual = actual_values - predicted_values
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    total_sum_squares = float(np.sum(np.square(actual_values - np.mean(actual_values))))
    r2 = float(1.0 - np.sum(np.square(residual)) / total_sum_squares) if total_sum_squares else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _partition_range(partition: pd.DataFrame) -> dict[str, str]:
    return {
        "anchor_start": pd.Timestamp(partition["open_time"].min()).isoformat(),
        "anchor_end": pd.Timestamp(partition["open_time"].max()).isoformat(),
        "target_end": pd.Timestamp(partition[TARGET_END_COLUMN].max()).isoformat(),
    }


def train_volatility_regressor(
    split: ChronologicalSplit,
    *,
    tracking_uri: str,
    prediction_writer: Callable[[list[dict]], int] | None = None,
) -> VolatilityTrainingResult:
    """Fit on train, select rounds using validation, then evaluate test once.

    The persistence baseline predicts the current trailing ``realized_vol_15m``
    feature. Both model and baseline metrics are reported in the target's
    unannualized decimal scale.
    """
    if not tracking_uri.strip():
        raise ValueError("an MLflow tracking URI is required")
    partitions = {"train": split.train, "validation": split.validation, "test": split.test}
    for partition_name, partition in partitions.items():
        if partition.empty:
            raise ValueError(f"{partition_name} partition must not be empty")
        select_model_features(partition)
        target = pd.to_numeric(partition[TARGET_COLUMN], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError(f"{partition_name} target must be finite and non-negative")

    try:
        import mlflow
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError(
            "Training requires the optional packages in ml/requirements-training.txt"
        ) from exc

    train_x = select_model_features(split.train)
    validation_x = select_model_features(split.validation)
    test_x = select_model_features(split.test)
    train_y = split.train[TARGET_COLUMN].to_numpy(dtype=float)
    validation_y = split.validation[TARGET_COLUMN].to_numpy(dtype=float)
    test_y = split.test[TARGET_COLUMN].to_numpy(dtype=float)

    train_matrix = xgb.DMatrix(train_x, label=train_y, feature_names=MODEL_FEATURES)
    validation_matrix = xgb.DMatrix(
        validation_x, label=validation_y, feature_names=MODEL_FEATURES
    )
    test_matrix = xgb.DMatrix(test_x, feature_names=MODEL_FEATURES)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="volatility-xgb-15m"):
        booster = xgb.train(
            params=BOOSTER_PARAMETERS,
            dtrain=train_matrix,
            num_boost_round=NUM_BOOST_ROUNDS,
            evals=[(validation_matrix, "validation")],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=False,
        )
        best_iteration = int(getattr(booster, "best_iteration", NUM_BOOST_ROUNDS - 1))
        prediction_range = (0, best_iteration + 1)
        validation_prediction = np.maximum(
            0.0, booster.predict(validation_matrix, iteration_range=prediction_range)
        )
        test_prediction = np.maximum(
            0.0, booster.predict(test_matrix, iteration_range=prediction_range)
        )

        baseline_validation = split.validation["realized_vol_15m"].to_numpy(dtype=float)
        baseline_test = split.test["realized_vol_15m"].to_numpy(dtype=float)
        metrics = {
            **{
                f"validation_xgb_{name}": value
                for name, value in regression_metrics(validation_y, validation_prediction).items()
            },
            **{
                f"validation_persistence_{name}": value
                for name, value in regression_metrics(validation_y, baseline_validation).items()
            },
            **{
                f"test_xgb_{name}": value
                for name, value in regression_metrics(test_y, test_prediction).items()
            },
            **{
                f"test_persistence_{name}": value
                for name, value in regression_metrics(test_y, baseline_test).items()
            },
        }

        split_metadata = {
            "train": _partition_range(split.train),
            "validation": _partition_range(split.validation),
            "test": _partition_range(split.test),
            "train_validation_cutoff": split.train_validation_cutoff.isoformat(),
            "validation_test_cutoff": split.validation_test_cutoff.isoformat(),
            "embargo_minutes": split.embargo_minutes,
        }
        logged_parameters = {
            "model_name": MODEL_NAME,
            "feature_set_version": FEATURE_SET_VERSION,
            "target_definition": TARGET_DEFINITION,
            "horizon_minutes": VOLATILITY_HORIZON_MINUTES,
            "random_seed": RANDOM_SEED,
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "num_boost_round": NUM_BOOST_ROUNDS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_iteration": best_iteration,
            "booster_parameters": json.dumps(BOOSTER_PARAMETERS, sort_keys=True),
            "split_ranges": json.dumps(split_metadata, sort_keys=True),
            "xgboost_version": xgb.__version__,
            "mlflow_version": mlflow.__version__,
        }
        mlflow.log_params(logged_parameters)
        mlflow.set_tags(
            {
                "task": "volatility_regression",
                "model_name": MODEL_NAME,
                "feature_set_version": FEATURE_SET_VERSION,
                "target_definition": TARGET_DEFINITION,
            }
        )
        mlflow.log_metrics(metrics)

        artifact_metadata = {
            **logged_parameters,
            "feature_names": MODEL_FEATURES,
            "metrics": metrics,
        }
        with tempfile.TemporaryDirectory(prefix="volatility_model_") as temporary_directory:
            artifact_directory = Path(temporary_directory)
            model_path = artifact_directory / "volatility_model.json"
            metadata_path = artifact_directory / "volatility_model_metadata.json"
            booster.save_model(str(model_path))
            metadata_path.write_text(json.dumps(artifact_metadata, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(model_path), artifact_path="model")
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        registered_version = log_registered_xgboost_model(
            mlflow,
            booster=booster,
            model_name=MODEL_NAME,
            model_artifact_name="registered_model",
            input_example=train_x.head(5),
        )
        run_id = mlflow.active_run().info.run_id

    prediction_records = [
        {
            "symbol": row.symbol,
            "interval": row.interval,
            "open_time": row.open_time.to_pydatetime(),
            "feature_set_version": row.feature_set_version,
            "model_name": MODEL_NAME,
            "model_version": registered_version,
            "prediction": repr(float(prediction)),
            "prediction_value": float(prediction),
            "confidence": None,
            "scoring_context": "historical_test",
        }
        for row, prediction in zip(split.test.itertuples(index=False), test_prediction)
    ]
    persisted = prediction_writer(prediction_records) if prediction_writer else 0
    return VolatilityTrainingResult(
        model_name=MODEL_NAME,
        mlflow_run_id=run_id,
        registered_model_version=registered_version,
        best_iteration=best_iteration,
        train_rows=len(split.train),
        validation_rows=len(split.validation),
        test_rows=len(split.test),
        metrics=metrics,
        persisted_prediction_rows=persisted,
    )
