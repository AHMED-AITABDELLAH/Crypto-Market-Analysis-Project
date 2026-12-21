"""Check Gold readiness and describe the training coverage."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=2))
def prepare_gold_for_training_task():
    """Fail early if no feature-ready Gold rows are available."""
    from ml.data.load_data import load_market_features

    frame = load_market_features()
    if frame.empty:
        raise ValueError("Gold has no feature-ready rows; model training cannot start.")
    return {
        "status": "ready",
        "rows": int(len(frame)),
        "symbols": sorted(frame["symbol"].dropna().astype(str).unique().tolist()),
        "latest_open_time": str(frame["open_time"].max()),
    }
