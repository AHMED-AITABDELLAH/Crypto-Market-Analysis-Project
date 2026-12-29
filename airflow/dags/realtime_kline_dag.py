"""Event-driven Binance kline ingestion and live prediction DAG.

The DAG imports its numbered task modules from the matching
``scripts/realtime_kline_ingestion`` folder. The DAG file declares only the
orchestration graph; reusable database, feature, and scoring logic stays in
those scripts. The Kafka AssetWatcher filters for closed candles (k.x=true).

Task order: validate -> Bronze -> Silver -> Gold -> select row -> four parallel
scoring branches -> combine -> publish Kafka -> persist PostgreSQL history.
"""

from datetime import timedelta
import os

from airflow.providers.apache.kafka.triggers.await_message import AwaitMessageTrigger
from airflow.sdk import DAG, Asset, AssetWatcher

from scripts.realtime_kline_ingestion.task_01_validate_closed_klines import validate_closed_klines
from scripts.realtime_kline_ingestion.task_02_store_raw_events import store_raw_events
from scripts.realtime_kline_ingestion.task_03_etl_klines_to_silver import etl_klines_to_silver
from scripts.realtime_kline_ingestion.task_04_generate_gold_features import generate_gold_features_task
from scripts.realtime_kline_ingestion.task_05_select_live_features import select_live_features_task
from scripts.realtime_kline_ingestion.task_06_predict_price_direction import price_direction_prediction_task
from scripts.realtime_kline_ingestion.task_07_predict_volatility import volatility_prediction_task
from scripts.realtime_kline_ingestion.task_08_classify_market_regime import market_regime_prediction_task
from scripts.realtime_kline_ingestion.task_09_score_anomalies import anomaly_scoring_task
from scripts.realtime_kline_ingestion.task_10_combine_prediction_events import combine_prediction_events_task
from scripts.realtime_kline_ingestion.task_11_publish_predictions import publish_predictions_task
from scripts.realtime_kline_ingestion.task_12_save_prediction_history import save_prediction_history_task


KAFKA_TOPIC = os.environ.get("KAFKA_TOPIC_RAW_KLINES", "market.raw.spot.klines")
KAFKA_CONNECTION_ID = os.environ.get("KAFKA_CONN_ID", "kafka_default")

# Chemin pointé (dotted path) résolu par le triggerer, pas un import Python.
KAFKA_FILTER_FUNCTION = (
    "scripts.realtime_kline_ingestion.step_00_filter_closed_kline_event.capture_closed_kline"
)

closed_kline_asset = Asset(
    name="binance_closed_kline",
    watchers=[
        AssetWatcher(
            name="binance_closed_kline_watcher",
            trigger=AwaitMessageTrigger(
                topics=[KAFKA_TOPIC],
                apply_function=KAFKA_FILTER_FUNCTION,
                kafka_config_id=KAFKA_CONNECTION_ID,
                poll_timeout=1,
                poll_interval=0.1,
            ),
        )
    ],
)

default_args = {
    "owner": "ahmed",
    "retries": 3,
    "retry_delay": timedelta(seconds=30),
    "retry_exponential_backoff": True,
}

with DAG(
    dag_id="realtime_kline_ingestion",
    description="Kafka closed klines -> validation -> Bronze -> Silver candles",
    schedule=[closed_kline_asset],
    start_date=None,
    catchup=False,
    # A clean Airflow metadata database must start the Kafka watcher by default.
    is_paused_upon_creation=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["binance", "kafka", "bronze", "silver"],
) as dag:

    # `triggering_asset_events` est injecté automatiquement depuis le contexte
    # Airflow : pas besoin de le passer explicitement.
    validated_envelopes = validate_closed_klines()
    raw_event_ids = store_raw_events(validated_envelopes)
    silver_result = etl_klines_to_silver(raw_event_ids)
    gold_feature_result = generate_gold_features_task(raw_event_ids, silver_result)
    selected_features = select_live_features_task(raw_event_ids, gold_feature_result)

    # The four model outputs deliberately run in parallel after Gold is ready.
    direction_result = price_direction_prediction_task(selected_features)
    volatility_result = volatility_prediction_task(selected_features)
    regime_result = market_regime_prediction_task(selected_features)
    anomaly_result = anomaly_scoring_task(selected_features)

    combined_events = combine_prediction_events_task(
        direction_result, volatility_result, regime_result, anomaly_result
    )
    published_predictions = publish_predictions_task(combined_events)
    save_prediction_history_task(published_predictions)
