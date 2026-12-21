"""Compare volatility candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from ml.tracking.model_promotion import compare_and_register_supervised


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_volatility_task():
    """Register the trained XGBoost volatility model as the champion."""
    return compare_and_register_supervised("volatility_prediction")
