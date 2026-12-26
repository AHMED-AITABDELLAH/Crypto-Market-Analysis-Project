"""Train the K-Means market regime candidate."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import run_trainer_module


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_regime_kmeans_task():
    """Run the All-ml-models K-Means trainer and return its MLflow summary."""
    result = run_trainer_module("ml.models.regime.kmeans.train")
    return {**result, "status": "finished", "candidate": "kmeans"}
