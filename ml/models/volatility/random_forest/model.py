"""Train and evaluate a Random Forest candidate for 15-minute volatility."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.common.metrics import regression_metrics
from ml.models.volatility.target import (
    TARGET_COLUMN,
    TARGET_DEFINITION,
    TARGET_END_COLUMN,
    VOLATILITY_HORIZON_MINUTES,
    ChronologicalSplit,
    select_model_features,
)

MODEL_NAME = "random_forest_volatility_regressor"
EXPERIMENT_NAME = "crypto-volatility-regression-random-forest-15m"
RUN_NAME = "volatility-random-forest-15m"


@dataclass(frozen=True)
class RandomForestConfig:
    """Initial, reproducible Random Forest candidate configuration."""

    n_estimators: int = 100
    max_depth: int | None = 12
    min_samples_split: int = 10
    min_samples_leaf: int = 5
    max_features: float | str | None = 0.8
    max_samples: float | None = 0.8
    random_state: int = 42
    n_jobs: int = -1

    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError("max_depth must be None or at least 1")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if self.max_samples is not None and not 0 < self.max_samples <= 1:
            raise ValueError("max_samples must be None or a fraction in (0, 1]")
        if self.random_state < 0:
            raise ValueError("random_state must be non-negative")
        if self.n_jobs == 0:
            raise ValueError("n_jobs must not be 0")
        if isinstance(self.max_features, float) and not 0 < self.max_features <= 1:
            raise ValueError("a float max_features value must be in (0, 1]")
        if isinstance(self.max_features, int) and self.max_features < 1:
            raise ValueError("an integer max_features value must be at least 1")
        if isinstance(self.max_features, str) and self.max_features not in {"sqrt", "log2"}:
            raise ValueError("string max_features must be 'sqrt' or 'log2'")


@dataclass(frozen=True)
class RandomForestTrainingResult:
    model_name: str
    mlflow_run_id: str
    model_uri: str
    train_rows: int
    validation_rows: int
    test_rows: int
    metrics: dict[str, float]
    parameters: dict[str, Any]


def _partition_range(partition: pd.DataFrame) -> dict[str, str]:
    return {
        "anchor_start": pd.Timestamp(partition["open_time"].min()).isoformat(),
        "anchor_end": pd.Timestamp(partition["open_time"].max()).isoformat(),
        "target_end": pd.Timestamp(partition[TARGET_END_COLUMN].max()).isoformat(),
    }


def _validated_partition(
    partition: pd.DataFrame,
    *,
    name: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    if partition.empty:
        raise ValueError(f"{name} partition must not be empty")
    matrix = select_model_features(partition)
    target = pd.to_numeric(partition[TARGET_COLUMN], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError(f"{name} target must be finite and non-negative")
    return matrix, target


def train_random_forest_volatility(
    split: ChronologicalSplit,
    *,
    tracking_uri: str,
    config: RandomForestConfig = RandomForestConfig(),
) -> RandomForestTrainingResult:
    """Fit on the shared train split and report validation/test metrics.

    This logs a candidate MLflow model and its metadata, but does not register
    the candidate in the Model Registry or write its predictions to production
    prediction tables.
    """
    if not tracking_uri.strip():
        raise ValueError("an MLflow tracking URI is required")

    try:
        import mlflow
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise RuntimeError(
            "Random Forest training requires scikit-learn and MLflow from "
            "ml/requirements-training.txt"
        ) from exc

    train_x, train_y = _validated_partition(split.train, name="train")
    validation_x, validation_y = _validated_partition(split.validation, name="validation")
    test_x, test_y = _validated_partition(split.test, name="test")

    model = RandomForestRegressor(**asdict(config))
    model.fit(train_x, train_y)
    validation_prediction = model.predict(validation_x)
    test_prediction = model.predict(test_x)

    metrics = {
        **{
            f"validation_random_forest_{metric}": value
            for metric, value in regression_metrics(validation_y, validation_prediction).items()
        },
        **{
            f"validation_persistence_{metric}": value
            for metric, value in regression_metrics(
                validation_y,
                validation_x["realized_vol_15m"].to_numpy(dtype=float),
            ).items()
        },
        **{
            f"test_random_forest_{metric}": value
            for metric, value in regression_metrics(test_y, test_prediction).items()
        },
        **{
            f"test_persistence_{metric}": value
            for metric, value in regression_metrics(
                test_y,
                test_x["realized_vol_15m"].to_numpy(dtype=float),
            ).items()
        },
    }

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    parameters: dict[str, Any] = {
        **asdict(config),
        "model_name": MODEL_NAME,
        "feature_set_version": FEATURE_SET_VERSION,
        "target_definition": TARGET_DEFINITION,
        "horizon_minutes": VOLATILITY_HORIZON_MINUTES,
        "train_fraction": 0.70,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
        "train_rows": len(split.train),
        "validation_rows": len(split.validation),
        "test_rows": len(split.test),
    }
    logged_parameters = {
        key: ("None" if value is None else value)
        for key, value in parameters.items()
    }
    mlflow_parameters = {
        key: (json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value)
        for key, value in logged_parameters.items()
    }

    with mlflow.start_run(run_name=RUN_NAME):
        mlflow.log_params(mlflow_parameters)
        mlflow.set_tags(
            {
                "task": "volatility_regression",
                "model_name": MODEL_NAME,
                "model_family": "random_forest",
                "model_role": "candidate",
                "feature_set_version": FEATURE_SET_VERSION,
                "target_definition": TARGET_DEFINITION,
            }
        )
        mlflow.log_metrics(metrics)

        metadata = {
            **parameters,
            "feature_names": MODEL_FEATURES,
            "split_ranges": {
                "train": _partition_range(split.train),
                "validation": _partition_range(split.validation),
                "test": _partition_range(split.test),
                "train_validation_cutoff": split.train_validation_cutoff.isoformat(),
                "validation_test_cutoff": split.validation_test_cutoff.isoformat(),
                "embargo_minutes": split.embargo_minutes,
            },
            "metrics": metrics,
        }
        with tempfile.TemporaryDirectory(prefix="volatility_random_forest_") as temporary_directory:
            metadata_path = Path(temporary_directory) / "random_forest_metadata.json"
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            input_example=train_x.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("MLflow ended the run before its model URI was available")
        run_id = str(active_run.info.run_id)
        model_uri = str(model_info.model_uri)

    return RandomForestTrainingResult(
        model_name=MODEL_NAME,
        mlflow_run_id=run_id,
        model_uri=model_uri,
        train_rows=len(split.train),
        validation_rows=len(split.validation),
        test_rows=len(split.test),
        metrics=metrics,
        parameters=parameters,
    )
