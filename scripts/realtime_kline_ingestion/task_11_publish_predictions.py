"""Publish combined scoring events to the predictions Kafka topic."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import publish_prediction_events


@task(retries=3, retry_delay=timedelta(seconds=10))
def publish_predictions_task(events):
    """Publish keyed JSON events to the configured processed topic."""
    return publish_prediction_events(events)
