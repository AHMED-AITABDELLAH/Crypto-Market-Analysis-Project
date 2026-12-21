"""Score current market anomalies with the detector or cold-start rules."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import score_live_anomalies


@task(retries=2, retry_delay=timedelta(seconds=10))
def anomaly_scoring_task(selected_rows):
    """Score anomalies using the champion or causal rules at cold start."""
    return score_live_anomalies(selected_rows)
