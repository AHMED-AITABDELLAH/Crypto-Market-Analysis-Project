"""Train candidate market models, compare them, and publish MLflow champions."""

from datetime import timedelta

import pendulum
from airflow.sdk import DAG

from scripts.ml_model_retraining.task_01_prepare_gold_data import prepare_gold_for_training_task
from scripts.ml_model_retraining.task_02_train_direction_logistic import train_direction_logistic_task
from scripts.ml_model_retraining.task_03_train_direction_xgboost import train_direction_xgboost_task
from scripts.ml_model_retraining.task_04_compare_register_direction import compare_register_direction_task
from scripts.ml_model_retraining.task_05_train_volatility_xgboost import train_volatility_xgboost_task
from scripts.ml_model_retraining.task_05b_train_volatility_random_forest import train_volatility_random_forest_task
from scripts.ml_model_retraining.task_06_compare_register_volatility import compare_register_volatility_task
from scripts.ml_model_retraining.task_07_train_regime_kmeans import train_regime_kmeans_task
from scripts.ml_model_retraining.task_08_train_regime_gmm import train_regime_gmm_task
from scripts.ml_model_retraining.task_09_compare_register_regime import compare_register_regime_task
from scripts.ml_model_retraining.task_10_train_anomaly import train_anomaly_isolation_forest_task
from scripts.ml_model_retraining.task_11_register_anomaly import register_anomaly_champion_task


with DAG(
    dag_id="ml_model_retraining",
    description="Train model candidates, compare validation scores, and register champions",
    schedule=timedelta(days=15),
    start_date=pendulum.datetime(2026, 12, 26, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    # Run one heavy ML trainer at a time to prevent RAM spikes in Docker/WSL2
    # while keeping realtime_kline_ingestion's 4 scoring branches parallel.
    max_active_tasks=1,
    # Wait for the first full 15-day interval before running (never fires on boot).
    is_paused_upon_creation=False,
    default_args={
        "owner": "ahmed",
        "retries": 1,
    },
    tags=["ml", "training", "mlflow", "model-registry"],
) as dag:
    # Readiness check completes before any model candidate starts fitting.
    training_data = prepare_gold_for_training_task()

    # Candidate pairs run in parallel, then converge on one compare/register task.
    direction_logistic = train_direction_logistic_task()
    direction_xgboost = train_direction_xgboost_task()
    direction_comparison = compare_register_direction_task(direction_logistic, direction_xgboost)
    training_data >> [direction_logistic, direction_xgboost]

    volatility_xgboost = train_volatility_xgboost_task()
    volatility_random_forest = train_volatility_random_forest_task()
    volatility_comparison = compare_register_volatility_task(
        volatility_xgboost, volatility_random_forest
    )
    training_data >> [volatility_xgboost, volatility_random_forest]

    regime_kmeans = train_regime_kmeans_task()
    regime_gmm = train_regime_gmm_task()
    regime_comparison = compare_register_regime_task(regime_kmeans, regime_gmm)
    training_data >> [regime_kmeans, regime_gmm]

    anomaly_training = train_anomaly_isolation_forest_task()
    anomaly_registration = register_anomaly_champion_task(anomaly_training)
    training_data >> anomaly_training
