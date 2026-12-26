"""Check Gold readiness and describe the training coverage."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=2))
def prepare_gold_for_training_task():
    """Fail early if no feature-ready Gold rows are available."""
    from ml.common.market_data import load_training_frames

    features, candles = load_training_frames()
    if features.empty:
        raise ValueError("Gold has no feature-ready rows; model training cannot start.")
    return {
        "status": "ready",
        "rows": int(len(features)),
        "candle_rows": int(len(candles)),
        "symbols": sorted(features["symbol"].dropna().astype(str).unique().tolist()),
        "latest_open_time": str(features["open_time"].max()),
    }
