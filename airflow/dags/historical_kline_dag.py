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
