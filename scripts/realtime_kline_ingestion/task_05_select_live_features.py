"""Select the newly generated, feature-ready Gold rows for live scoring."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import select_live_feature_rows


@task(retries=3, retry_delay=timedelta(seconds=30))
def select_live_features_task(raw_event_ids, feature_result):
    """Return current ready rows and bounded context for scoring branches."""
    return select_live_feature_rows(raw_event_ids, feature_result)
