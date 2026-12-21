"""Predict future volatility from the current ready Gold feature row."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import predict_volatility


@task(retries=2, retry_delay=timedelta(seconds=10))
def volatility_prediction_task(selected_rows):
    """Use the registered volatility champion when one is available."""
    return predict_volatility(selected_rows)
