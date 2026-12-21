"""Train the XGBoost direction candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_direction_xgboost_task():
    """Run the existing XGBoost trainer and log its MLflow run."""
    from ml.direction.xgboost.train import main
    main()
    return {"status": "finished", "candidate": "xgboost"}
