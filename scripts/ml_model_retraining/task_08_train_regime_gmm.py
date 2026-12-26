"""Train the Gaussian Mixture market regime candidate."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import run_trainer_module


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_regime_gmm_task():
    """Run the All-ml-models Gaussian Mixture trainer and return its MLflow summary."""
    result = run_trainer_module("ml.models.regime.gaussian_mixture.train")
    return {**result, "status": "finished", "candidate": "gmm"}
