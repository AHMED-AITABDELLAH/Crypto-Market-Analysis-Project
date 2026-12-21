"""Train and evaluate the Isolation Forest anomaly candidate."""

from datetime import timedelta

from airflow.sdk import task


@task(retries=1, retry_delay=timedelta(minutes=5))
def train_anomaly_isolation_forest_task():
    """Train and validate the detector, then register its MLflow version."""
    import os

    from ml.anomalies.isolation_forest.data import load_ready_anomaly_features
    from ml.anomalies.isolation_forest.rules import RuleConfig
    from ml.anomalies.isolation_forest.store import write_market_anomalies
    from ml.anomalies.isolation_forest.trainer import train_isolation_forest

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not configured for anomaly training.")
    features = load_ready_anomaly_features(symbol="BTCUSDT")
    result = train_isolation_forest(
        features,
        tracking_uri=tracking_uri,
        prediction_writer=write_market_anomalies,
        rule_config=RuleConfig(),
    )
    return {
        "status": "finished",
        "candidate": "isolation_forest",
        "model_name": result.model_name,
        "model_version": result.registered_model_version,
        "run_id": result.mlflow_run_id,
    }
