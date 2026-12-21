"""Generate Gold features from the closed candles processed by this DAG run."""

from datetime import timedelta

from airflow.sdk import task

from services.database.feature_generation import generate_realtime_features


@task(retries=3, retry_delay=timedelta(seconds=30))
def generate_gold_features_task(raw_event_ids, etl_result):
    """Write shared v1 Gold features after Silver ETL succeeds."""
    return generate_realtime_features(raw_event_ids, etl_result)
