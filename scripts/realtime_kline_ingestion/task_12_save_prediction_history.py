"""Persist published prediction and anomaly output history in PostgreSQL."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import save_prediction_history


@task(retries=3, retry_delay=timedelta(seconds=30))
def save_prediction_history_task(published):
    """Idempotently upsert records after Kafka publication succeeds."""
    return save_prediction_history(published)
