"""Predict the next 15-minute price direction from a ready Gold row."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import predict_price_direction


@task(retries=2, retry_delay=timedelta(seconds=10))
def price_direction_prediction_task(selected_rows):
    """Use the MLflow champion if present; safely skip at cold start."""
    return predict_price_direction(selected_rows)
