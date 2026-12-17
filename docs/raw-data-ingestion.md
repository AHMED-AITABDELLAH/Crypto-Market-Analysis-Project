# Market data ingestion

## Real-time flow

```text
Binance WebSocket
    -> Kafka: market.raw.spot.klines
    -> Airflow Kafka AssetWatcher (closed candles only)
    -> validate payload
    -> bronze.raw_market_events
    -> normalize/upsert
    -> silver.candles
    -> gold.market_features
```

The WebSocket publisher sends each original BTCUSDT 1-minute Kline update to
Kafka. Airflow filters for closed candles (`k.x == true`) before triggering the
real-time DAG. The DAG and task code are in
[`realtime_kline_dag.py`](../airflow/dags/realtime_kline_dag.py) and
[`scripts/realtime_kline_ingestion/`](../scripts/realtime_kline_ingestion/).
The Kafka event and its topic, partition, and offset are retained in Bronze;
Silver stores normalized candles. Shared Gold feature generation runs only
after Silver ETL succeeds.

## Historical flow

The production historical DAG is
[`historical_kline_dag.py`](../airflow/dags/historical_kline_dag.py). On each
run it reads the configured symbols, intervals, and coverage start, identifies
missing closed candles from Silver, fetches those candles from Binance REST to
`bronze.raw_historical_klines`, ETLs them into Silver, creates Gold features,
and marks a non-empty batch complete. Historical REST rows use a separate
Bronze table because they do not have Kafka coordinates.

Historical and real-time writes converge on `silver.candles`, keyed by
`(symbol, interval, open_time)`. Gap detection queries Silver, so an already
present candle is not fetched again. A successful run may therefore report no
work and insert no historical Bronze rows.

## SQL files

All application SQL lives in `database/`. The database initializer is
[`001_initialize_database.sql`](../database/001_initialize_database.sql).
Numbered files `002` through `016` contain SQL statements used by the real-time,
historical, and feature-generation tasks. Task code loads these files rather
than embedding SQL queries.

## Docker Compose and database access

Copy `.env.example` to `.env` when setting up a new checkout, review the local
credentials, and start the stack:

```powershell
docker compose up --build -d
```

Compose starts Kafka, PostgreSQL, the Binance publisher, Airflow, and MLflow.
The Airflow scheduler triggers the historical DAG three times sequentially
when its container starts. Re-running `docker compose up -d` while the
scheduler is already running does not restart it and does not create another
set of startup runs.

PostgreSQL persists project data in the `postgres_data` volume. Inspect the
three main candle tables with a database client:

- `bronze.raw_market_events`: Kafka-sourced raw events.
- `bronze.raw_historical_klines`: Binance REST historical candles.
- `silver.candles`: normalized closed candles from both sources.

Airflow's development UI is at `http://localhost:8080`; its development login
is configured in Compose. MLflow's experiment UI is at
`http://localhost:5000` by default. MLflow metadata and artifacts persist in
the `mlflow_data` volume.
