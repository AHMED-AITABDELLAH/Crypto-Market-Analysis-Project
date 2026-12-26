"""Train and evaluate the Isolation Forest anomaly candidate."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import run_trainer_module


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_anomaly_isolation_forest_task():
    """Run the All-ml-models Isolation Forest trainer and return its MLflow summary."""
    result = run_trainer_module("ml.models.anomaly.isolation_forest.train")
    return {**result, "status": "finished", "candidate": "isolation_forest"}
