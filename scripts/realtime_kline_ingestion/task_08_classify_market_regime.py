"""Classify the market regime from recent Gold feature context."""

from datetime import timedelta

from airflow.sdk import task

from services.predictions.live_prediction_service import classify_market_regime


@task(retries=2, retry_delay=timedelta(seconds=10))
def market_regime_prediction_task(selected_rows):
    """Score ready rows with the registered regime champion, if available."""
    return classify_market_regime(selected_rows)
