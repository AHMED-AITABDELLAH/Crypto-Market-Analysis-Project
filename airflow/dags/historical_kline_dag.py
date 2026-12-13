# Production historical Binance Kline ingestion and recovery DAG.
#
# TODO (teammate):
# - Implement the production historical Airflow DAG in this file.
# - Set dag_id="historical_kline_ingestion" so it matches the startup trigger
#   configured in docker-compose.yaml.
# - Wire the five task functions from scripts/historical_kline_ingestion/ in
#   order: prepare execution context -> find missing ranges -> fetch klines to
#   bronze -> ETL bronze batch to silver -> mark batch complete.
# - Use the environment-configured coverage start date (do not pass a test
#   override) and set max_active_runs=1 and catchup=False.



"""
Production historical Binance Kline ingestion and recovery DAG.

Workflow:
1. Prepare execution context (reads KLINE_SYMBOLS, KLINE_INTERVALS, and
   KLINE_COVERAGE_START_DATE from environment)
2. Find missing Kline ranges
3. Fetch missing Klines from Binance REST API into Bronze
4. Validate and upsert Bronze records into Silver
5. Generate Gold features for historical Silver candles
6. Mark the historical batch as complete
"""

from datetime import timedelta

import pendulum
from airflow.sdk import DAG

from airflow.sdk import DAG, task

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
from scripts.feature_generation.generate_features import generate_historical_features


@task(retries=3, retry_delay=pendulum.duration(seconds=30))
def feature_generation_task(batch_context, etl_result):
    """Write Gold features before a historical ingestion batch is completed."""
    return generate_historical_features(batch_context.get("batch_id"), etl_result)


default_args = {
    "owner": "ahmed",
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
}

with DAG(
    dag_id="historical_kline_ingestion",
    description=(
        "Historical Binance Kline ingestion, "
        "missing-data detection and recovery"
    ),
    start_date=pendulum.datetime(2026, 11, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=[
        "binance",
        "historical",
        "kline",
        "bronze",
        "silver",
        "recovery",
    ],
) as dag:

    # Task 01: Prepare execution context from environment configuration.
    # No test override is passed.
    execution_context = prepare_historical_execution_context()

    # Task 02: Identify missing Kline ranges in Silver.
    gap_context = find_missing_ranges(execution_context)

    # Task 03: Fetch missing Klines from Binance REST API into Bronze.
    batch_context = fetch_klines_to_bronze(
        execution_context,
        gap_context,
    )

    # Task 04: Validate Bronze records and upsert them into Silver.
    etl_result = etl_bronze_batch_to_silver(batch_context)

    # Task 05: Generate Gold rows; this task only runs after successful Silver ETL.
    feature_result = feature_generation_task(batch_context, etl_result)

    # Task 06: Mark the historical batch complete only after Gold succeeds.
    completion_result = mark_batch_complete(feature_result)
