"""Train the K-Means market regime candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_regime_kmeans_task():
    """Run the existing K-Means trainer and log its MLflow run."""
    from ml.regime.kmeans.train import main
    main()
    return {"status": "finished", "candidate": "kmeans"}
