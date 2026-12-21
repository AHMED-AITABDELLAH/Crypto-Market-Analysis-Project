"""Train the XGBoost volatility candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_volatility_xgboost_task():
    """Run the existing XGBoost volatility trainer and log its MLflow run."""
    from ml.volatility.xgboost.train import main
    main()
    return {"status": "finished", "candidate": "xgboost"}
