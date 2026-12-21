"""Airflow-callable training and model-promotion helpers."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
from sklearn.pipeline import Pipeline

from ml.evaluation.comparison import TASKS, compare_task
from ml.tracking.mlflow_config import configure_tracking

MODEL_NAMES = {
    "direction_classification": "price_direction_classifier",
    "volatility_prediction": "xgboost_volatility_regressor",
    "market_regime": "market_regime_classifier",
    "anomaly_detection": "isolation_forest_market_anomaly_detector",
}


def _best_completed_run(experiment_name: str, task_name: str):
    configure_tracking(mlflow, experiment_name)
    ranked = compare_task(experiment_name, TASKS[task_name])
    if ranked is None or ranked.empty:
        raise RuntimeError(f"No completed validation-scored run found for {task_name}.")
    return ranked.iloc[0]


def _artifact_path(run_id: str, artifact_name: str) -> Path:
    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=artifact_name,
    )
    return Path(downloaded)


def _register_sklearn_model(model, model_name: str, input_example=None) -> str:
    """Register a loadable estimator and move the stable champion alias."""
    with mlflow.start_run(run_name=f"register_champion_{model_name}"):
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=model_name,
            input_example=input_example,
        )
        version = getattr(info, "registered_model_version", None)
        if version is None:
            active = mlflow.active_run()
            versions = mlflow.MlflowClient().search_model_versions(
                f"name='{model_name}'"
            )
            run_id = active.info.run_id
            matching = [item for item in versions if item.run_id == run_id]
            if not matching:
                raise RuntimeError(f"Could not resolve registered version for {model_name}.")
            version = max(matching, key=lambda item: int(item.version)).version
    mlflow.MlflowClient().set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=str(version),
    )
    return str(version)


def compare_and_register_supervised(task_name: str) -> dict:
    """Select a winner with validation metrics and register it as champion."""
    if task_name == "volatility_prediction":
        experiment_name = TASKS[task_name]["experiment"]
        configure_tracking(mlflow, experiment_name)
        client = mlflow.MlflowClient()
        registered_name = MODEL_NAMES[task_name]
        versions = client.search_model_versions(f"name='{registered_name}'")
        if not versions:
            raise RuntimeError("The XGBoost volatility training task did not register a model.")
        selected = max(versions, key=lambda item: int(item.version))
        if not selected.run_id:
            raise RuntimeError("The selected volatility model version has no source run.")
        run = mlflow.get_run(selected.run_id)
        selection_metric = "validation_xgb_mae"
        selection_value = run.data.metrics.get(selection_metric)
        if selection_value is None:
            raise RuntimeError(
                f"The selected volatility run is missing {selection_metric}."
            )
        client.set_registered_model_alias(
            name=registered_name,
            alias="champion",
            version=str(selected.version),
        )
        return {
            "status": "champion_registered",
            "task": task_name,
            "selected_run_id": str(selected.run_id),
            "selected_candidate": run.data.params.get("model_name", "XGBoost"),
            "model_name": registered_name,
            "model_version": str(selected.version),
            "selection_metric": f"metrics.{selection_metric}",
            "selection_value": float(selection_value),
        }

    experiment_name = task_name
    best = _best_completed_run(experiment_name, task_name)
    run_id = str(best["run_id"])
    run = mlflow.get_run(run_id)
    model_label = str(run.data.params.get("model", ""))

    if task_name == "direction_classification":
        filename = "logistic_regression.joblib" if "Logistic" in model_label else "xgboost.joblib"
        model = joblib.load(_artifact_path(run_id, filename))
        input_example = None
    elif task_name == "market_regime":
        filename = "kmeans_regime.joblib" if "KMeans" in model_label else "gmm_regime.joblib"
        bundle = joblib.load(_artifact_path(run_id, filename))
        model = Pipeline([
            ("scaler", bundle["scaler"]),
            ("clusterer", bundle["model"]),
        ])
        input_example = None
    else:
        raise ValueError(f"Unsupported candidate comparison target: {task_name}")

    registered_name = MODEL_NAMES[task_name]
    version = _register_sklearn_model(model, registered_name, input_example)
    if task_name == "market_regime":
        mlflow.MlflowClient().set_model_version_tag(
            registered_name,
            version,
            "cluster_names",
            json.dumps({str(key): value for key, value in bundle.get("names", {}).items()}),
        )
    return {
        "status": "champion_registered",
        "task": task_name,
        "selected_run_id": run_id,
        "selected_candidate": model_label,
        "model_name": registered_name,
        "model_version": version,
        "selection_metric": TASKS[task_name]["primary"],
        "selection_value": float(best[TASKS[task_name]["primary"]]),
    }


def evaluate_and_register_anomaly() -> dict:
    """Assign the champion alias to the model version registered by training."""
    configure_tracking(mlflow, "anomaly_detection")
    model_name = MODEL_NAMES["anomaly_detection"]
    versions = mlflow.MlflowClient().search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError("The anomaly training task did not register a model version.")
    selected = max(versions, key=lambda item: int(item.version))
    mlflow.MlflowClient().set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=str(selected.version),
    )
    return {
        "status": "champion_registered",
        "task": "anomaly_detection",
        "selected_run_id": str(selected.run_id),
        "model_name": model_name,
        "model_version": str(selected.version),
    }
