"""Train the Logistic Regression direction candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_direction_logistic_task():
    """Run the existing Logistic Regression trainer and log its MLflow run."""
    from ml.direction.logistic_regression.train import main
    main()
    return {"status": "finished", "candidate": "logistic_regression"}
