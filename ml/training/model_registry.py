"""Small helpers for logging and resolving registered XGBoost versions."""

from __future__ import annotations

import importlib
from typing import Any


def mlflow_flavor(mlflow: Any, flavor_name: str) -> Any:
    """Resolve a lazily exposed MLflow flavor module."""
    flavor = getattr(mlflow, flavor_name, None)
    return flavor if flavor is not None else importlib.import_module(f"mlflow.{flavor_name}")


def log_registered_xgboost_model(
    mlflow: Any,
    *,
    booster: Any,
    model_name: str,
    model_artifact_name: str,
    input_example: Any,
) -> str:
    """Log a loadable MLflow model and return its registered version string."""
    model_info = mlflow_flavor(mlflow, "xgboost").log_model(
        xgb_model=booster,
        name=model_artifact_name,
        registered_model_name=model_name,
        input_example=input_example,
    )
    return registered_version_from_info(mlflow, model_name, model_info)


def registered_version_from_info(mlflow: Any, model_name: str, model_info: Any) -> str:
    """Resolve a registered version from model info or the active source run."""
    version = getattr(model_info, "registered_model_version", None)
    if version is not None:
        return str(version)

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("MLflow ended the run before model registration could be verified")
    run_id = str(active_run.info.run_id)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    matching = [item for item in versions if str(item.run_id) == run_id]
    if not matching:
        raise RuntimeError(
            f"MLflow logged the model but no registered version for {model_name} "
            f"references source run {run_id}"
        )
    return str(max(matching, key=lambda item: int(item.version)).version)
