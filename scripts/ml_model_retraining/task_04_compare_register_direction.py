"""Compare direction candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from ml.tracking.model_promotion import compare_and_register_supervised


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_direction_task():
    """Select by validation macro-F1 and update the direction champion alias."""
    return compare_and_register_supervised("direction_classification")
