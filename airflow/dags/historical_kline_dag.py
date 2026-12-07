"""Production historical Binance Kline ingestion and recovery DAG."""

from datetime import timedelta

from airflow.sdk import DAG

from scripts.historical_kline_ingestion.task_01_prepare_execution_context import (
    prepare_historical_execution_context,
)
from scripts.historical_kline_ingestion.task_02_find_missing_ranges import (
    find_missing_ranges,
)
from scripts.historical_kline_ingestion.task_03_fetch_klines_to_bronze import (
    fetch_klines_to_bronze,
)
from scripts.historical_kline_ingestion.task_04_etl_bronze_batch_to_silver import (
    etl_bronze_batch_to_silver,
)
from scripts.historical_kline_ingestion.task_05_mark_batch_complete import (
    mark_batch_complete,
)


with DAG(
    dag_id="historical_kline_ingestion",
    description=(
        "Historical Binance Kline initialization and gap recovery "
        "through the latest eligible closed candle."
    ),
    schedule="0 * * * *",
    start_date=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "ahmed",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["historical", "binance", "bronze", "silver"],
) as dag:
    execution_context = prepare_historical_execution_context()
    missing_ranges = find_missing_ranges(execution_context)
    historical_batch = fetch_klines_to_bronze(execution_context, missing_ranges)
    silver_result = etl_bronze_batch_to_silver(historical_batch)
    mark_batch_complete(silver_result)
