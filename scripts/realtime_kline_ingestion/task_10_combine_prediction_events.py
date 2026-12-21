"""Combine prediction and anomaly events into one publication batch."""

from airflow.sdk import task

from services.predictions.live_prediction_service import combine_prediction_events


@task
def combine_prediction_events_task(direction, volatility, regime, anomaly):
    """Collect the four parallel branch results into a JSON event list."""
    return combine_prediction_events(direction, volatility, regime, anomaly)
