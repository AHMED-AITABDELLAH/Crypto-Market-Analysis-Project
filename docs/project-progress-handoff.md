# Crypto Market Analysis: Project Progress Handoff

**Snapshot date:** 2026-12-13  
**Working branch:** `feature/Historical-worflow`

This document describes the current repository state after merging the Gold
feature-generation branch. It replaces the older conflicting status notes.

## Current system

The project analyzes Binance Spot data, currently `BTCUSDT` 1-minute candles.
It uses Kafka for real-time events, Airflow for orchestration, PostgreSQL for
Bronze/Silver/Gold data, Python for ingestion and feature calculations, and
Docker Compose for local services.

### Real-time

```text
Binance WebSocket -> market.raw.spot.klines -> Airflow Kafka watcher
  -> validate closed event -> bronze.raw_market_events
  -> upsert silver.candles -> gold.market_features
```

The watcher accepts final Kline updates (`k.x == true`). The raw event keeps
Kafka topic, partition, and offset for traceability.

### Historical

The production DAG `historical_kline_ingestion` prepares coverage from current
configuration, detects missing minutes in Silver, fetches only those gaps from
Binance REST into `bronze.raw_historical_klines`, upserts them to
`silver.candles`, generates Gold features, then marks a non-empty historical
batch complete. Historical and real-time data use separate Bronze tables and
share the Silver candle key `(symbol, interval, open_time)`.

`KLINE_SYMBOLS`, `KLINE_INTERVALS`, and `KLINE_COVERAGE_START_DATE` are read
from the read-only `.env` mount on each task run. Current `.env` coverage start
is `2026-08-01`.

### Gold and MLflow

Shared feature code is in `ml/features/feature_engineering.py`; Airflow tasks
call it through `ml.features.generate_features` (the existing
`scripts/feature_generation/generate_features.py` import remains available). The v1
feature set supports closed 1-minute candles and writes versioned rows to
`gold.market_features`. Prediction and anomaly tables exist, but model
training, registration, prediction, and anomaly scoring are not implemented.

MLflow is included as a local tracking server. Its UI is at
`http://localhost:5000`; Airflow clients use `http://mlflow:5000`. It stores
metadata in SQLite and artifacts on a persistent `mlflow_data` volume. The
server image and Python client dependency are pinned to MLflow `3.18.1`. See
[`mlflow-and-experiment-tracking.md`](mlflow-and-experiment-tracking.md).
Verified on 2026-12-13: the MLflow service is healthy, the Airflow scheduler
container imports MLflow 3.18.1 and can query the tracking server, and Airflow
reports no DAG import errors. No experiment run has been logged yet.

## Recent verification

The Compose scheduler startup hook triggers the historical DAG three times
sequentially whenever the scheduler container starts. Running `docker compose
up -d` while the scheduler is already running does not trigger another set.

On 2026-12-13, all three startup runs succeeded:

| Run ID | Result |
|---|---|
| `compose_startup_20261213T153247_1` | No missing Silver candles; no historical Bronze batch created. |
| `compose_startup_20261213T153339_2` | No missing Silver candles; no historical Bronze batch created. |
| `compose_startup_20261213T153426_3` | No missing Silver candles; no historical Bronze batch created. |

Those runs read the then-current coverage start of `2026-09-01` and confirmed
that Silver already covered through each target time. Their successful
no-work result was expected; the historical flow does not duplicate existing
Silver candles into the historical Bronze table.

After `.env` changed to `KLINE_COVERAGE_START_DATE=2026-08-01`, the separate
manual run `manual__2026-12-13T15:47:20.708219+00:00` picked up the new value.
It found the full August gap and one missing minute at `2026-12-13T15:46:00Z`,
fetched and stored `44,641` historical Bronze candles in 46 REST pages, ETL'd
all `44,641` into Silver with zero invalid rows, and marked batch
`031bf57e-e7b3-4b57-9461-6fc5f55498e7` complete. This confirmed that editing
the mounted `.env` takes effect on a subsequent run without rebuilding Airflow.

The Gold feature branch was merged after those historical runs. Its feature
generation is now present in both DAGs, but no post-merge DAG run has yet
verified Gold writes end to end. The repository currently has no automated test
files; syntax compilation, Compose validation, and DAG import checks passed on
2026-12-13.

## Important paths

- `airflow/dags/`: production historical and event-driven real-time DAGs.
- `scripts/historical_kline_ingestion/`: historical task code.
- `scripts/realtime_kline_ingestion/`: real-time task code.
- `ml/features/generate_features.py`: database job that writes Gold features;
  `scripts/feature_generation/` retains its compatibility entry point.
- `ml/features/`: reusable feature calculations.
- `database/001_initialize_database.sql`: project schemas and table DDL.
- `database/002` through `database/016`: task queries and feature DDL.
- `docker-compose.yaml`: Kafka, PostgreSQL, publisher, Airflow, and MLflow.
- `docs/raw-data-ingestion.md`: current Bronze/Silver ingestion flow.
- `docs/gold-layer-and-feature-generation.md`: Gold feature behavior.

## Next work

1. Run one bounded historical DAG and one Kafka-triggered real-time DAG after
   the merge; verify `gold.market_features` writes and historical batch state.
2. Add MLflow experiment logging to the future model-training workflow, then
   define the training/serving contract and label horizons.
3. Add automated tests for task functions. Test invalid Bronze payloads and
   retry/rollback paths; decide how to handle
   the known Kafka consumer backlog behavior.
