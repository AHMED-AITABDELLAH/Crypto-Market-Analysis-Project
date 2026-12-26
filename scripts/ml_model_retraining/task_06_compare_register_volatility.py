"""Compare volatility candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import promote_best_candidate


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_volatility_task(xgboost_result: dict, random_forest_result: dict):
    """Select by lowest validation MAE and update the volatility champion alias."""
    return promote_best_candidate(
        [xgboost_result, random_forest_result],
        metric_key=("validation_xgb_mae", "validation_random_forest_mae"),
        higher_is_better=False,
        task_name="volatility_prediction",
    )
