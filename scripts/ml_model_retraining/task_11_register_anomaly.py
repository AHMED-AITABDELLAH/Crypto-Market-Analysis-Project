"""Mark the trained Isolation Forest version as the MLflow champion."""

from datetime import timedelta

from airflow.sdk import task

from ml.tracking.model_promotion import evaluate_and_register_anomaly


@task(retries=2, retry_delay=timedelta(seconds=30))
def register_anomaly_champion_task():
    """Assign the latest evaluated Isolation Forest version to champion."""
    return evaluate_and_register_anomaly()
