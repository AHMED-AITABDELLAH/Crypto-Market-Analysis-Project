"""Compare direction candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import promote_best_candidate


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_direction_task(logistic_result: dict, xgboost_result: dict):
    """Select by validation macro-F1 and update the direction champion alias."""
    return promote_best_candidate(
        [logistic_result, xgboost_result],
        metric_key="macro_f1",
        higher_is_better=True,
        task_name="direction_classification",
    )
