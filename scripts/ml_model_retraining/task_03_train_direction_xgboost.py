"""Train the XGBoost direction candidate."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import run_trainer_module


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_direction_xgboost_task():
    """Run the All-ml-models XGBoost direction trainer and return its MLflow summary."""
    result = run_trainer_module("ml.models.direction.xgboost.train")
    return {**result, "status": "finished", "candidate": "xgboost"}
