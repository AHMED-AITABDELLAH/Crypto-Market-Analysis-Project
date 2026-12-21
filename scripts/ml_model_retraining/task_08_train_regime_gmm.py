"""Train the Gaussian Mixture market regime candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_regime_gmm_task():
    """Run the existing Gaussian Mixture trainer and log its MLflow run."""
    from ml.regime.gaussian_mixture.train import main
    main()
    return {"status": "finished", "candidate": "gmm"}
