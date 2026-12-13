# Crypto Market Analysis — Project Progress Handoff

**Snapshot date:** 2026-12-13  
**Current branch:** `feature/Historical-worflow`

This document records the project direction, verified work, current implementation, and remaining work. Historical ingestion (`005`–`011` SQL scripts and historical Bronze tables) is **implemented and verified end-to-end**. The production DAG runs three times on scheduler startup; those startup checks found no gaps, and a later .env change to August 1 was applied by a successful 44,641-candle initialization.

## Project goal and working agreements

The project analyzes Binance Spot market data, starting with **BTCUSDT 1-minute candles**. It demonstrates real-time ingestion, historical recovery/backfill, validation and ETL, PostgreSQL Bronze/Silver/Gold layers, Airflow orchestration, Kafka, and eventually anomaly analysis and dashboards. Historical ETL uses Python and PostgreSQL directly; the project has decided not to use Spark or PySpark.

## Progress timeline

1. **Kafka connectivity:** the Python Kafka producer and consumer were implemented and successfully exchanged JSON messages. The topic `market.raw.spot.klines` was created in the local Kafka broker.
2. **Live market source:** the Binance WebSocket client was tested independently, then connected to the Kafka producer. The consumer received actual BTCUSDT Kline JSON, including both forming updates (`x=false`) and closed candles (`x=true`).
3. **Database foundation:** PostgreSQL schemas and the Bronze/Silver candle tables were initialized. Bronze stores original events; Silver stores normalized candles with an idempotent candle key.
4. **Event-driven real-time orchestration:** Airflow's Kafka watcher was integrated with the existing real-time task flow. Compose health checks and service dependencies were adjusted so the producer waits for the Kafka watcher and scheduler. Warm `stop`/`up` restarts start faster than removing and recreating the whole stack with `down`.
5. **Historical architecture & SQL implementation:** historical recovery was separated from the live path using `bronze.raw_historical_klines` and `bronze.historical_ingestion_batches`. All five Python tasks under `scripts/historical_kline_ingestion/` and SQL scripts `005`–`011` were implemented, along with the manual test DAG [test_historical_kline_dag.py](../airflow/dags/test_historical_kline_dag.py).
6. **End-to-end verification (2026-12-05):** after applying the new historical Bronze tables to the existing `postgres_data` volume (resolving the 2026-12-04 `UndefinedTable` failure), `test_historical_kline_backfill` succeeded end-to-end in both `initialization` mode (`49,691` candles backfilled across 22 gap ranges) and `recovery` mode (`19` then `2` incremental candles). A full `silver.candles` audit confirmed `50,052` continuous `BTCUSDT 1m` closed candles (`2026-11-01 00:00:00Z` to `2026-12-05 18:11:00Z`) with `0` gaps, `0` duplicates, and `0` Bronze/Silver mismatches.
7. **Automatic database initialization & historical DAG startup trigger (2026-12-05 / 2026-12-06):** updated `airflow-init` in [docker-compose.yaml](../docker-compose.yaml) to execute [001_initialize_database.sql](../database/001_initialize_database.sql) via `psycopg` (`DATABASE_URL`) before `airflow db migrate` on every `docker compose up`, without adding an extra service. During active development, new tables (e.g., Gold layer tables) are added directly to [001_initialize_database.sql](../database/001_initialize_database.sql) with `CREATE ... IF NOT EXISTS`; versioned migrations can be introduced later if existing tables need structural modifications. Also created [historical_kline_dag.py](../airflow/dags/historical_kline_dag.py) as a comments-only TODO file expecting `dag_id="historical_kline_ingestion"`, and updated `airflow-scheduler` in [docker-compose.yaml](../docker-compose.yaml) to unpause and trigger `historical_kline_ingestion` automatically on startup once defined.
8. **Shared feature engineering v1 (2026-12-08):** added [feature_engineering.py](../ml/features/feature_engineering.py), deterministic demo candles, and synthetic tests. The module loads closed 1m candles from `silver.candles` using `DATABASE_URL`, sorts by symbol/time, drops duplicate `(symbol, open_time)` rows keeping the last, restarts past-only calculations at missing-minute gaps, exposes `MODEL_FEATURES` and `LEVEL_COLUMNS`, and writes Parquet from its CLI. Formula definitions and processing rules are documented in [feature-definitions.md](feature-definitions.md). Verification passed: `python -m pytest ml/tests -q` (7 tests) and the demo CLI (180 rows, 120 feature-ready). The database-backed feature load was not run because `DATABASE_URL` was not set.
9. **Gold feature and model-output tables (2026-12-08):** extended [001_initialize_database.sql](../database/001_initialize_database.sql) with `gold.market_features`, `gold.market_predictions`, and `gold.market_anomalies`. Feature rows are keyed by candle and feature-set version, retain source candle values and segment/readiness metadata, and contain all v1 features. Prediction and anomaly rows carry model and feature-set lineage and reference their feature row. These tables have not yet been applied to or verified against a live database.
7. **Automatic database initialization & historical DAG startup trigger (2026-12-05 / 2026-12-06):** updated `airflow-init` in [docker-compose.yaml](../docker-compose.yaml) to execute [001_initialize_database.sql](../database/001_initialize_database.sql) via `psycopg` (`DATABASE_URL`) before `airflow db migrate` on every `docker compose up`, without adding an extra service. During active development, new tables (e.g., Gold layer tables) are added directly to [001_initialize_database.sql](../database/001_initialize_database.sql) with `CREATE ... IF NOT EXISTS`; versioned migrations can be introduced later if existing tables need structural modifications. Also created [historical_kline_dag.py](../airflow/dags/historical_kline_dag.py) as the implemented production DAG with `dag_id="historical_kline_ingestion"`; the scheduler startup hook now triggers it three times sequentially.

Agreed working boundaries:

- The existing real-time WebSocket/Kafka/Airflow workflow stays as it is while historical work is verified.
- Historical ingestion is a separate workflow. Python fetches Binance REST Klines, and Python streams, validates, and upserts historical Bronze rows into Silver in bounded batches. Spark/PySpark are not used.
- Airflow owns orchestration. Task functions live under root-level `scripts/`, grouped by workflow. [test_historical_kline_dag.py](../airflow/dags/test_historical_kline_dag.py) runs the five task scripts manually for the November 2026 test window, while [historical_kline_dag.py](../airflow/dags/historical_kline_dag.py) currently contains TODO comments only for the production historical owner to implement with `dag_id="historical_kline_ingestion"`.
- All SQL files live under `database/` (`001_initialize_database.sql` for idempotent schema DDL, `002`–`011` for task queries); Python tasks load SQL from files and do not embed query text.
- Historical records use a **separate Bronze table** from real-time Kafka events, so their different source metadata and formats cannot be confused.
- Historical recovery must detect gaps inside the configured coverage range. Looking only at the latest timestamp is not enough.
- The fallback coverage start defaults to January 1 of the current UTC year. Symbols, intervals, and coverage date are configured through environment variables. The current .env value is `KLINE_COVERAGE_START_DATE=2026-08-01`, which was confirmed by the later successful manual initialization run.

## Current real-time flow

```text
Binance WebSocket
       │ raw Kline update JSON
       ▼
Kafka topic: market.raw.spot.klines
       │ Airflow Kafka watcher filters for closed candles (k.x == true)
       ▼
Existing real-time Airflow/Python tasks
       ├── validate
       ├── write original message to bronze.raw_market_events
       └── transform/upsert into silver.candles
```

The WebSocket client connects to Binance's BTCUSDT 1-minute Kline stream and publishes the original JSON message. Binance sends repeated updates during a minute, and `x == true` marks the final candle update used by the current Airflow event filter.

The existing real-time DAG is [realtime_kline_dag.py](../airflow/dags/realtime_kline_dag.py). It uses an Airflow Kafka watcher and calls the existing task scripts under `scripts/realtime_kline_ingestion/`. **No DAG or real-time task file was changed as part of the historical implementation.**

The professor's Phase 1 template calls for three Kafka **topics** (raw, processed, anomalies), not three separate Kafka clusters. The project currently has the raw topic `market.raw.spot.klines`. Separate processed/anomaly topics and anomaly publishing are discussed future work.

## Current PostgreSQL design

The initializer [001_initialize_database.sql](../database/001_initialize_database.sql) creates the `bronze`, `silver`, `gold`, and `airflow_metadata` schemas. It defines:

- `bronze.raw_market_events` for real-time raw events. Its Kafka topic, partition, and offset columns are required, and their combined position is unique.
- `bronze.historical_ingestion_batches` for tracking historical backfill batches (`batch_id`, `execution_mode`, `coverage_start`, `target_end`, `status` in `('pending', 'completed')`, `silver_candle_count`, `invalid_candle_count`).
- `bronze.raw_historical_klines` for historical REST raw payloads, keyed by `(symbol, interval, open_time)` with `batch_id` referencing `bronze.historical_ingestion_batches` and indexed by `(batch_id, symbol, interval, open_time)`.
- `silver.candles` for normalized candles, keyed by `(symbol, interval, open_time)` with `CHECK` constraints (`open/high/low/close > 0`, `volume >= 0`, `close_time > open_time`, `high_price >= low_price`) so real-time and historical ETL converge on one Silver candle.
- The `gold` schema is present for future analytical products; no Gold tables are currently defined.

### Automatic candles-database initialization vs. Airflow metadata

Although both share the `postgres` service, **market-data initialization is kept separate from Airflow's `airflow_metadata` schema**:

- `airflow-init` in [docker-compose.yaml](../docker-compose.yaml) connects to `DATABASE_URL` via `psycopg` and executes [001_initialize_database.sql](../database/001_initialize_database.sql) before running `airflow db migrate` on every `docker compose up`.
- This avoids adding a separate Docker service and ensures both new and existing `postgres_data` volumes receive new `CREATE ... IF NOT EXISTS` tables (such as upcoming Gold tables) automatically. If existing tables later require non-additive changes (`ALTER TABLE`, etc.), the project can shift to a versioned migration strategy. `docker compose config --quiet` passed, and `airflow-init` exited successfully during the 2026-12-13 scheduler restart.

### Agreed historical Bronze separation

Historical REST records go to `bronze.raw_historical_klines`, not `bronze.raw_market_events`, and `bronze.historical_ingestion_batches` tracks batch identity and completion. The same candle can appear once in each raw table when real-time and historical sources overlap (confirmed in PostgreSQL: overlapping candles match identically on close price and volume), while `silver.candles` converges on a single normalized row per `(symbol, interval, open_time)`.

## Historical task scripts and SQL files

The package is `scripts/historical_kline_ingestion/`. Its tasks and implemented SQL contracts are:

| Order | Script/function | SQL file(s) | Responsibility |
|---|---|---|---|
| 1 | `task_01_prepare_execution_context.py` / `prepare_historical_execution_context` | `005_get_silver_coverage.sql` | Load configuration, calculate the latest eligible closed candle, and query earliest/latest/count coverage in `silver.candles`. Reports `initialization` when coverage does not begin at the configured start (even when recent real-time rows exist) and `recovery` otherwise. |
| 2 | `task_02_find_missing_ranges.py` / `find_missing_ranges` | `006_find_missing_kline_ranges.sql` | Generate expected 1-minute series in PostgreSQL, left-join closed Silver candles, and return compact inclusive missing islands `(missing_start, missing_end)`. |
| 3 | `task_03_fetch_klines_to_bronze.py` / `fetch_klines_to_bronze` | `007_create_historical_batch.sql`, `008_insert_historical_klines.sql` | Create/reuse the batch idempotently, fetch missing ranges from Binance REST in pages of up to 1,000 Klines (retrying transient HTTP/network failures), verify minute-by-minute 1m completeness, and upsert original JSONB arrays into `bronze.raw_historical_klines`. |
| 4 | `task_04_etl_bronze_batch_to_silver.py` / `etl_bronze_batch_to_silver` | `009_select_historical_klines_for_python_etl.sql`, `010_upsert_historical_candles_to_silver.sql` | Stream only the active `batch_id` with a PostgreSQL server-side named cursor (`1,000`-row fetches), validate OHLCV/timestamps, log and skip invalid candle rows, and upsert valid candles into `silver.candles` in `500`-row batches inside one all-or-nothing transaction. |
| 5 | `task_05_mark_batch_complete.py` / `mark_batch_complete` | `011_mark_historical_batch_complete.sql` | Mark the historical batch `completed` with `completed_at`, `silver_candle_count`, and `invalid_candle_count`, verifying `rowcount == 1`. |

The manual test DAG is [test_historical_kline_dag.py](../airflow/dags/test_historical_kline_dag.py). It uses a DAG-local coverage start of **2026-11-01**, `schedule=None`, `catchup=False`, and `max_active_runs=1`.

`scripts/historical_kline_ingestion/database.py` reuses the established database connection and SQL-file path and raises an explicit error if a SQL file contains only TODO comments.

## Docker and historical ETL state

The current Compose stack defines Kafka, PostgreSQL, the Binance WebSocket producer, and Airflow's init, API server, scheduler, DAG processor, and Triggerer services (`LocalExecutor`, no Redis). Compose readiness checks hold the producer until Kafka, the Kafka watcher, and the scheduler are healthy.

Historical task 1 reads `KLINE_SYMBOLS`, `KLINE_INTERVALS`, and `KLINE_COVERAGE_START_DATE` from the read-only `.env` bind mount at runtime (container path `/opt/airflow/project.env`), falling back to Compose environment values when a key is absent. Editing these Kline settings takes effect on the next historical DAG run without recreating Airflow containers. Recreate the Airflow services once after adding or changing this mount in Compose.

Historical ETL runs in Python inside the Airflow task container (no Spark/PySpark, Java, or JDBC driver). In the 2026-12-05 full-month test (`49,691` rows), Task 3 (`fetch_klines_to_bronze`) took ~7m 01s across 70 Binance REST pages (~6s per 1,000-row `executemany` page), while Task 4 (`etl_bronze_batch_to_silver`) streamed and upserted all `49,691` rows in ~5.2s. For a full-year initialization (~490k candles), Task 3's `executemany` cadence (~65–70 minutes) could later be sped up with `psycopg` `COPY` if needed, though it works reliably as-is.

## Kafka and persistence notes

- The current Kafka topic is `market.raw.spot.klines`.
- A 24-hour topic-specific retention override was applied earlier and then reverted; the topic uses the broker's default retention configuration.
- The Compose file has no Kafka data volume. `docker compose stop` followed by `docker compose up` preserves the existing Kafka container data and committed consumer offsets; `docker compose down` removes the Kafka container (wiping topic data/offsets). PostgreSQL uses the named `postgres_data` volume and is preserved by normal `down` unless volumes are explicitly removed.
- **Observed Kafka consumer lag behavior (2026-12-05):** after `stop`/`up` restarts where `binance-websocket` kept producing into Kafka ahead of `airflow-triggerer`, consumer group `airflow-closed-kline-watcher` accumulated a `2,844`-message (~95-minute) backlog (`CURRENT-OFFSET=4126`, `LOG-END-OFFSET=6970`). Because `AwaitMessageTrigger` (`poll_interval=2`, `max_active_runs=1`) triggers roughly 1 DAG run per minute (~30 messages × 2s ≈ 60s), real-time ingestion remains behind by that constant lag instead of catching up on its own. Two Airflow-native, hands-free fixes were identified for the next step (no dedicated non-Airflow consumer service):
  1. **Startup offset reset + lower `poll_interval`:** automatically reset `airflow-closed-kline-watcher` to `--to-latest` on startup and lower `poll_interval` in [realtime_kline_dag.py](../airflow/dags/realtime_kline_dag.py), letting historical recovery backfill any downtime gap into `silver.candles`.
  2. **Airflow micro-batch drain:** replace the 1-message `AssetWatcher` trigger with a scheduled Airflow task that drains all available closed candles in one batch (using the existing list-compatible `task_01`–`task_03` scripts), preserving every Kafka event in `bronze.raw_market_events`.

## Verification and review status

- **Feature component verification (2026-12-08):** `python -m pytest ml/tests -q` passed (`7 passed`); `python ml/features/feature_engineering.py --demo --out ml/data/features_demo.parquet` succeeded with `180` rows and `120` feature-ready rows; `git diff --check` passed. The Parquet demo uses the installed `pyarrow` engine. The database path was skipped because `DATABASE_URL` was absent.
- **Gold schema DDL status (2026-12-08):** added idempotent feature, prediction, and anomaly tables and supporting indexes to [001_initialize_database.sql](../database/001_initialize_database.sql). SQL execution and FK validation against PostgreSQL remain to be verified.
- **Syntax & config checks:** AST parsing passed for all 7 historical Python files, [test_historical_kline_dag.py](../airflow/dags/test_historical_kline_dag.py), and [historical_kline_dag.py](../airflow/dags/historical_kline_dag.py). `docker compose config --quiet` exited `0` after the `airflow-init` and `airflow-scheduler` updates.
- **End-to-end historical runs (2026-12-05):**
  - `manual__2026-12-05T17:51:55.632935+00:00` (`initialization`, batch `053db885-5cb2-48af-9dc5-56d17412eec3`): `49,691` candles fetched (70 API pages, 22 missing ranges) and upserted to Silver; `0` invalid rows; marked `completed`.
  - `manual__2026-12-05T18:10:44.000227+00:00` (`recovery`, batch `f8a0fc60-c78a-451f-bc27-5d576f8c7fbc`): `19` incremental missing minutes recovered and marked `completed`.
  - `manual__2026-12-05T18:12:01.526104+00:00` (`recovery`, batch `da6e3d55-02ea-4457-96c4-d120a4174c8e`): `2` incremental missing minutes recovered and marked `completed`.
- **Database audit (2026-12-05):** `silver.candles` (`BTCUSDT 1m`) verified with `50,052` continuous closed rows (`2026-11-01 00:00:00+00` to `2026-12-05 18:11:00+00`), `0` missing minutes, `0` duplicates, `0` OHLCV/alignment/null anomalies, and `0` value mismatches against `bronze.raw_historical_klines` (`49,712` rows) or overlapping `bronze.raw_market_events` (`212` closed events).
- **Remaining untested edge cases:**
  - Live execution of `airflow-init` running [001_initialize_database.sql](../database/001_initialize_database.sql) before `airflow db migrate`, and `airflow-scheduler` triggering `historical_kline_ingestion` on startup (pending next `docker compose up -d`).
  - Fault-injection tests for invalid Bronze payloads (`invalid_candle_count > 0` and all-invalid batches) and mid-run retries/rollbacks in Task 4 / Task 5.
  - Non-blocking Airflow 3 deprecation warning in Task 4 and Task 5 logs: `airflow.exceptions.AirflowFailException` should be updated to `airflow.sdk.exceptions.AirflowFailException`.

### Additional verification (2026-12-13)

The three automatic scheduler-startup runs (`compose_startup_20261213T153247_1`, `compose_startup_20261213T153339_2`, and `compose_startup_20261213T153426_3`) all succeeded in `recovery` mode with no Silver gaps. Their task logs showed `raw_candle_count: 0` and no batch to ETL. The first run saw 149,252 `BTCUSDT 1m` Silver candles from the configured start (`2026-09-01T00:00:00Z`) through its target (`2026-12-13T15:31:00Z`); later runs advanced their target through 15:32Z and 15:33Z. No new rows were expected from these runs because Silver already contained the requested coverage.

After changing `.env` to `KLINE_COVERAGE_START_DATE=2026-08-01`, the separate manual run `manual__2026-12-13T15:47:20.708219+00:00` read the new value and succeeded in `initialization` mode. It detected the full August gap and one missing minute at `2026-12-13T15:46:00Z`, fetched 44,641 raw candles in 46 Binance REST pages, ETL'd all 44,641 into Silver with zero invalid rows, and marked batch `031bf57e-e7b3-4b57-9461-6fc5f55498e7` completed. All five task states were `success`. This verifies that changing the mounted `.env` affects a subsequent DAG run without rebuilding the Airflow image.

When inspecting results, keep the destinations straight: real-time Kafka payloads go to `bronze.raw_market_events`, historical REST payloads go to `bronze.raw_historical_klines`, and normalized candles from both workflows go to `silver.candles`. The automatic runs produced no new historical Bronze rows because they found no missing Silver candles; the later manual initialization produced the historical Bronze rows listed above.

The `.env` file currently sets `KLINE_COVERAGE_START_DATE=2026-08-01`. The three startup runs used the preceding value (`2026-09-01`); the later manual run confirmed the August value was picked up.

## Next work, in order

1. Decide and implement the hands-free Kafka backlog fix for `realtime_kline_ingestion` (startup offset reset to `--to-latest` plus a lower `poll_interval`, or an Airflow micro-batch drain).
2. Update the deprecated `AirflowFailException` imports in `task_04_etl_bronze_batch_to_silver.py` and `task_05_mark_batch_complete.py` to `airflow.sdk.exceptions.AirflowFailException`, then test invalid-row and retry fault paths.
3. Design Gold layer tables, processed/anomaly Kafka topics, and anomaly detection as the next milestone.
1. Run bounded end-to-end checks of the implemented historical and real-time feature-generation tasks and verify Gold rows and historical batch status.
2. Optionally optimize Task 3 Bronze inserts with `psycopg` `COPY` for full-year backfills.
3. Decide and implement the hands-free Kafka backlog fix for `realtime_kline_ingestion` (startup offset reset to `--to-latest` + lower `poll_interval`, or Airflow micro-batch drain).
4. Update the deprecated `AirflowFailException` import in `task_04_etl_bronze_batch_to_silver.py` and `task_05_mark_batch_complete.py` to `airflow.sdk.exceptions.AirflowFailException`, and test invalid-row / retry fault paths.
5. Decide whether the 250-candle EMA/MACD warm-up is sufficient or exact long-history parity is required.
6. Define the training/serving contract and model registry workflow using MLflow; then populate the existing prediction/anomaly output tables from versioned models.
7. Decide and implement processed/anomaly Kafka topics and anomaly publishing after the Gold and model paths are established.

## Gold feature-generation update (2026-12-08)

This section supersedes older status statements above that describe the production historical DAG as a TODO or Gold schema/feature generation as unimplemented.

- `database/012_gold_market_features.sql` is an idempotent migration for `gold.market_features` and its indexes. It was applied successfully to the local PostgreSQL database. Supporting target/context/upsert SQL lives in `database/013` through `database/016`.
- `scripts/feature_generation/generate_features.py` uses the shared `ml/features/feature_engineering.py` implementation. It resolves target candles from the historical batch or real-time Bronze event IDs, loads up to 250 preceding closed candles per contiguous target range, and upserts only the target rows. The bounded history is a practical warm-up; recursive EMA/MACD values may differ slightly from a calculation seeded at the start of a very long uninterrupted series.
- `airflow/dags/historical_kline_dag.py` now runs `feature_generation_task` after Silver ETL and before marking its batch complete. `airflow/dags/realtime_kline_dag.py` remains event-driven and runs the same feature task after Silver ETL.
- `docker-compose.yaml` mounts `ml/` into Airflow and applies migration `012` during `airflow-init`. `airflow/requirements.txt` includes pandas and NumPy.
- Validation on 2026-12-08: `python -m pytest ml/tests -q` passed (`12 passed`); Python compilation, `git diff --check`, and `docker compose config --quiet` passed. The migration and feature SQL were checked against the local database, Airflow images were rebuilt, and `airflow dags list-import-errors` returned `No data found`.
- The historical and real-time DAGs have not been run end to end with feature writes. Unit tests are present in `ml/tests/`, but the user requested excluding test files from the planned push for now. Do not stage the unrelated ML plan PDF in `docs/`.
- The inspected documentation does not define direction or volatility labels and horizons, so no label table was created. Team decisions remain on label definitions, exact long-history EMA state, and a bounded end-to-end DAG run.

For the next handoff, prioritize a bounded historical DAG run and one Kafka-triggered real-time run, then verify `gold.market_features` and historical batch status in PostgreSQL. The current local branch is `feature/Historical-worflow`; the planned feature branch name is `feature/gold-feature-generation`.
