"""Train candidate market models, compare them, and publish MLflow champions."""

from airflow.sdk import DAG

from scripts.ml_model_retraining.task_01_prepare_gold_data import prepare_gold_for_training_task
from scripts.ml_model_retraining.task_02_train_direction_logistic import train_direction_logistic_task
from scripts.ml_model_retraining.task_03_train_direction_xgboost import train_direction_xgboost_task
from scripts.ml_model_retraining.task_04_compare_register_direction import compare_register_direction_task
from scripts.ml_model_retraining.task_05_train_volatility_xgboost import train_volatility_xgboost_task
from scripts.ml_model_retraining.task_06_compare_register_volatility import compare_register_volatility_task
from scripts.ml_model_retraining.task_07_train_regime_kmeans import train_regime_kmeans_task
from scripts.ml_model_retraining.task_08_train_regime_gmm import train_regime_gmm_task
from scripts.ml_model_retraining.task_09_compare_register_regime import compare_register_regime_task
from scripts.ml_model_retraining.task_10_train_anomaly import train_anomaly_isolation_forest_task
from scripts.ml_model_retraining.task_11_register_anomaly import register_anomaly_champion_task


with DAG(
    dag_id="ml_model_retraining",
    description="Train model candidates, compare validation scores, and register champions",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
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
    direction_comparison = compare_register_direction_task()
    training_data >> [direction_logistic, direction_xgboost]
    [direction_logistic, direction_xgboost] >> direction_comparison

    volatility_xgboost = train_volatility_xgboost_task()
    volatility_comparison = compare_register_volatility_task()
    training_data >> volatility_xgboost >> volatility_comparison

    regime_kmeans = train_regime_kmeans_task()
    regime_gmm = train_regime_gmm_task()
    regime_comparison = compare_register_regime_task()
    training_data >> [regime_kmeans, regime_gmm]
    [regime_kmeans, regime_gmm] >> regime_comparison

    anomaly_training = train_anomaly_isolation_forest_task()
    anomaly_registration = register_anomaly_champion_task()
    training_data >> anomaly_training >> anomaly_registration
