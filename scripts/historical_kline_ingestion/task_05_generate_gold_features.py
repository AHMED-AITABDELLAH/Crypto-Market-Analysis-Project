"""Generate Gold feature rows for a successfully processed historical batch."""

from datetime import timedelta

from airflow.sdk import task

from services.database.feature_generation import generate_historical_features


@task(retries=3, retry_delay=timedelta(seconds=30))
def generate_historical_gold_features_task(batch_context, etl_result):
    """Generate only this batch's Gold targets and return completion context."""
    return generate_historical_features(batch_context.get("batch_id"), etl_result)
