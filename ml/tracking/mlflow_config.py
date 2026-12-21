"""Shared configuration for scripts that use the Compose MLflow server."""

from __future__ import annotations

import os
from typing import Any


def configure_tracking(mlflow: Any, experiment_name: str) -> str:
    """Configure a supplied MLflow client and return its tracking URI.

    Host runs should set MLFLOW_TRACKING_URI to ``http://localhost:5000``;
    Airflow containers receive ``http://mlflow:5000`` from Compose.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("Set MLFLOW_TRACKING_URI before using MLflow tracking.")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri
