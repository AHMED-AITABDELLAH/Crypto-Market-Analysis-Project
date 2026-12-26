"""Compare regime candidates and register the validation winner."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.model_promotion import promote_best_candidate


@task(retries=2, retry_delay=timedelta(seconds=30))
def compare_register_regime_task(kmeans_result: dict, gmm_result: dict):
    """Select by validation silhouette and update the regime champion alias."""
    return promote_best_candidate(
        [kmeans_result, gmm_result],
        metric_key="silhouette",
        higher_is_better=True,
        task_name="market_regime",
    )
