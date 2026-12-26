# Crypto Market Analysis: Project Progress Handoff

**Snapshot date:** 2026-12-26<br>
**Working branch:** `feature/full-ml-integration`

This document describes the current repository state after aligning `ml/` with
`origin/feature/All-ml-models` and wiring both `realtime_kline_ingestion` and
`ml_model_retraining` to the new package layout.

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
call it through `services/database/feature_generation.py`, which delegates to
`ml.features.generate_features`. The `ml/` directory matches
`origin/feature/All-ml-models` exactly (including `ml/artifacts/initial_models/`).

The real-time DAG scores ready Gold rows through four parallel branches via
`services/predictions/live_prediction_service.py`, publishes combined events to
Kafka, and saves output history to PostgreSQL. It supports both `sklearn` and
`xgboost` Booster MLflow flavors, decodes direction probabilities and raw
unannualized volatility values directly, and falls back to the checked-in
`ml/artifacts/initial_models/` artifacts (plus rule-based anomaly scoring) when
MLflow has no `@champion` yet.

The `ml_model_retraining` DAG is scheduled every **15 days**
(`start_date=2026-12-26`, `catchup=False`, `is_paused_upon_creation=False`), so
it never fires on first boot. It executes all `ml/models/` trainer CLIs in
subprocesses through `services/predictions/model_promotion.py` — including both
XGBoost and Random Forest volatility candidates — compares validation metrics
from each run's XCom outputs, and updates MLflow `@champion` aliases. All
current Python training/scoring reads the full available ready Gold history
(expanding window, chronological 70/15/15 split).

MLflow is included as a local tracking server. Its UI is at
`http://localhost:5000`; Airflow clients use `http://mlflow:5000`. It stores
metadata in SQLite and artifacts on a persistent `mlflow_data` volume. The
server image and Python client dependency are pinned to MLflow `3.18.1`. See
[`mlflow-and-experiment-tracking.md`](mlflow-and-experiment-tracking.md).
Verified on 2026-12-13: the MLflow service is healthy, the Airflow scheduler
container imports MLflow 3.18.1 and can query the tracking server, and Airflow
reports no DAG import errors. The new ML DAG wiring has received syntax and
Compose configuration checks, but live training, registration, and prediction
have not yet been verified in the running stack.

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
- `scripts/realtime_kline_ingestion/`: numbered real-time tasks and scoring helpers.
- `scripts/ml_model_retraining/`: numbered retraining and promotion tasks.
- `services/database/`: shared PostgreSQL and Gold feature-generation compatibility wrapper.
- `services/predictions/`: reusable live scoring (`live_prediction_service.py`), trainer subprocess runner & MLflow promotion (`model_promotion.py`), Kafka publishing, and output persistence.
- `ml/models/`: model training, evaluation, and anomaly scoring code from `origin/feature/All-ml-models`.
- `ml/features/generate_features.py`: database job that writes Gold features.
- `airflow/dags/ml_retraining_dag.py`: model training and comparison DAG.
- `ml/features/`: reusable feature calculations.
- `database/001_initialize_database.sql`: project schemas and table DDL.
- `database/002` through `database/016`: task queries and feature DDL.
- `docker-compose.yaml`: Kafka, PostgreSQL, publisher, Airflow, and MLflow.
- `docs/raw-data-ingestion.md`: current Bronze/Silver ingestion flow.
- `docs/gold-layer-and-feature-generation.md`: Gold feature behavior.

## Next work

1. Build the updated Airflow image and check DAG import errors.
2. Trigger `ml_model_retraining` and verify candidate comparisons, model
   registration, and MLflow `champion` aliases.
3. Send a closed candle through the real-time path and verify its event in
   Kafka and history row in PostgreSQL.
4. Add automated tests for scoring and promotion helpers.
