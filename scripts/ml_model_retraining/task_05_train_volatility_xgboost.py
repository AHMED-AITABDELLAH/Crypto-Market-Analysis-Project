"""Train the XGBoost volatility candidate."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import run_trainer_module


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_volatility_xgboost_task():
    """Run the All-ml-models XGBoost volatility trainer and return its MLflow summary."""
    result = run_trainer_module("ml.models.volatility.xgboost.train")
    return {**result, "status": "finished", "candidate": "xgboost"}
