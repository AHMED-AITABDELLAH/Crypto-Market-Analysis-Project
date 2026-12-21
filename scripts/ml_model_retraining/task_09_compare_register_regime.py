"""Compare regime candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from ml.tracking.model_promotion import compare_and_register_supervised


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_regime_task():
    """Select by validation silhouette and update the regime champion alias."""
    return compare_and_register_supervised("market_regime")
