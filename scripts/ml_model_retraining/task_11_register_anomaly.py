"""Mark the trained Isolation Forest version as the MLflow champion."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import promote_single_model


@task(retries=2, retry_delay=timedelta(seconds=30))
def register_anomaly_champion_task(anomaly_result: dict):
    """Assign the evaluated Isolation Forest version to champion."""
    return promote_single_model(anomaly_result, task_name="anomaly_detection")
