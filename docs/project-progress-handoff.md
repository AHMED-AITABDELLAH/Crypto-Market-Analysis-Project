# Crypto Market Analysis — Project Progress Handoff

**Snapshot date:** 2026-12-04  
**Current branch:** `feature/Historical-worflow`

This document records the project direction, verified work, current implementation, and remaining work. It is a handoff snapshot: historical ingestion is **not yet runnable end to end** because its SQL files are still TODOs and the historical database tables have not been implemented by the database teammate.

## Project goal and working agreements

The project analyzes Binance Spot market data, starting with **BTCUSDT 1-minute candles**. It demonstrates real-time ingestion, historical recovery/backfill, validation and ETL, PostgreSQL Bronze/Silver/Gold layers, Airflow orchestration, Kafka, and eventually anomaly analysis and dashboards. Historical ETL uses Python and PostgreSQL directly; the project has decided not to use Spark or PySpark.

## Progress timeline

1. **Kafka connectivity:** the Python Kafka producer and consumer were implemented and successfully exchanged JSON messages. The topic `market.raw.spot.klines` was created in the local Kafka broker.
2. **Live market source:** the Binance WebSocket client was tested independently, then connected to the Kafka producer. The consumer received actual BTCUSDT Kline JSON, including both forming updates (`x=false`) and closed candles (`x=true`).
3. **Database foundation:** PostgreSQL schemas and the Bronze/Silver candle tables were initialized. Bronze stores the original event and Kafka coordinates; Silver stores normalized candles with an idempotent candle key.
4. **Event-driven real-time orchestration:** Airflow's Kafka watcher was integrated with the existing real-time task flow. Compose health checks and service dependencies were adjusted so the producer waits for the Kafka watcher and scheduler. Warm `stop`/`up` restarts were observed to start faster than removing and recreating the whole stack with `down`.
5. **Historical architecture:** historical recovery was separated from the live path. The team agreed on a historical-only Bronze table and batch tracking. Historical ingestion and Bronze-to-Silver ETL use Python; the task scripts and SQL TODO contracts are present, but the historical tables and SQL are not implemented yet.
6. **Current review state:** a syntax-only check passed for all seven Python files in the historical package after the REST range-completeness fix.

Agreed working boundaries:

- The existing real-time WebSocket/Kafka/Airflow workflow stays as it is while historical work is added.
- Historical ingestion is a separate workflow. Python fetches Binance REST Klines, and Python streams, validates, and upserts historical Bronze rows into Silver in bounded batches. Spark/PySpark are not used.
- Airflow owns orchestration. Task functions live under root-level `scripts/`, grouped by workflow. The historical DAG is out of scope for this work and has not been created or changed here.
- The database teammate owns SQL implementation. New historical SQL files contain TODO comments only; Python tasks load SQL from files and do not contain SQL query text.
- Historical records use a **separate Bronze table** from real-time Kafka events, so their different source metadata and formats cannot be confused.
- Historical recovery must detect gaps inside the configured coverage range. Looking only at the latest timestamp is not enough.
- The current coverage start defaults to January 1 of the current UTC year. Symbols, intervals, and coverage date are configured through environment variables.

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

The WebSocket client connects to Binance's BTCUSDT 1-minute Kline stream and publishes the original JSON message. The producer/consumer communication and the integrated WebSocket-to-Kafka-to-consumer flow were previously tested; the consumer output included real Binance Kline payloads. Binance sends repeated updates during a minute, and `x == true` marks the final candle update used by the current Airflow event filter.

The existing real-time DAG is [realtime_kline_dag.py](../airflow/dags/realtime_kline_dag.py). It uses an Airflow Kafka watcher and calls the existing task scripts under `scripts/realtime_kline_ingestion/`. **No DAG or real-time task file was changed as part of the historical implementation.**

The professor's Phase 1 template calls for three Kafka **topics** (raw, processed, anomalies), not three separate Kafka clusters. The project currently has the raw topic `market.raw.spot.klines`. Separate processed/anomaly topics and anomaly publishing are discussed future work; they are not implemented by this handoff.

## Current PostgreSQL design

The existing initializer, [001_initialize_database.sql](../database/001_initialize_database.sql), creates the `bronze`, `silver`, `gold`, and `airflow_metadata` schemas. It currently defines:

- `bronze.raw_market_events` for real-time raw events. Its Kafka topic, partition, and offset columns are required, and their combined position is unique.
- `silver.candles` for normalized candles, keyed by `(symbol, interval, open_time)` so real-time and historical ETL can converge on one Silver candle.
- The Gold schema is present for future analytical products; no Gold tables are currently part of this historical work.

The existing real-time SQL files `002_insert_raw_market_event.sql`, `003_select_bronze_events_by_ids.sql`, and `004_upsert_silver_candle.sql` were already implemented and were left unchanged.

### Agreed historical Bronze separation

Historical REST records will go to `bronze.raw_historical_klines`, not `bronze.raw_market_events`. A separate `bronze.historical_ingestion_batches` table will track batch identity and completion. The database teammate still needs to define these tables. The TODO contract asks the historical raw table to retain one original REST Kline array per candle and identify it by symbol, interval, and candle open time; it does not need Kafka coordinates.

The same candle can therefore appear once in each raw table when real-time and historical sources overlap. That preserves source traceability. The Silver primary key makes both pipelines target the same normalized candle row.

## Historical task scripts now present

The package is `scripts/historical_kline_ingestion/`. Its tasks are:

| Order | Script/function | Responsibility |
|---|---|---|
| 1 | `task_01_prepare_execution_context.py` / `prepare_historical_execution_context` | Load configuration, calculate the latest eligible closed candle, and query the earliest/latest/count coverage in Silver for each configured pair. It reports initialization when coverage does not begin at the configured start, including when recent real-time rows already exist. It does not find internal gaps. |
| 2 | `task_02_find_missing_ranges.py` / `find_missing_ranges` | Ask the database for compact contiguous missing time ranges and return them as an Airflow-friendly list rather than a long vector of minute timestamps. |
| 3 | `task_03_fetch_klines_to_bronze.py` / `fetch_klines_to_bronze` | Fetch missing ranges from Binance REST in pages of up to 1,000 Klines and store each original response array in the historical Bronze table with batch metadata. It retries transient HTTP/network failures. |
| 4 | `task_04_etl_bronze_batch_to_silver.py` / `etl_bronze_batch_to_silver` | Stream only the historical batch from PostgreSQL with a server-side cursor; log and skip invalid candle rows, then upsert valid candles into Silver in bounded batches and one transaction. Database errors retry; invalid candles do not consume retries. |
| 5 | `task_05_mark_batch_complete.py` / `mark_batch_complete` | Mark the historical batch complete after the Python Silver transaction succeeds, even when invalid rows were skipped (including when all rows were skipped). Record both Silver and skipped-row counts. Transient database errors retry three times; the SQL update must be safe to repeat. |

`scripts/historical_kline_ingestion/database.py` reuses the established database connection and SQL-file path. It raises an explicit error if a task tries to use a SQL file that still contains only TODO comments.

## Historical SQL files for the database teammate

All new numbered historical SQL files contain TODO comments only:

| File | Required database-team contract |
|---|---|
| `005_get_silver_coverage.sql` | Return one row per requested pair with earliest/latest closed Silver timestamps and count inside the configured range. |
| `006_find_missing_kline_ranges.sql` | Find missing closed candles in Silver and return inclusive contiguous ranges, not one row per missing minute. |
| `007_create_historical_batch.sql` | Create/retrieve a batch idempotently and return its ID. |
| `008_insert_historical_klines.sql` | Store one original REST Kline JSONB array idempotently in the separate historical Bronze table; retries associate the record with the active batch. |
| `009_select_historical_klines_for_python_etl.sql` | Select every raw Kline row in the batch, including invalid payloads, in deterministic order for bounded Python streaming. |
| `010_upsert_historical_candles_to_silver.sql` | Upsert Python-transformed candles into the existing Silver key. |
| `011_mark_historical_batch_complete.sql` | Mark exactly one batch complete, record the Silver and skipped-invalid counts, and report the update count. |

The historical table definitions are recorded as TODOs in the existing initializer. The database teammate should also account for the fact that PostgreSQL's Docker entrypoint runs initializer files only when the data volume is first created. Updating the initializer alone will **not** add tables to an already initialized `postgres_data` volume; the database teammate will need to apply the schema changes to that database as well.

## Docker and historical ETL state

The current Compose stack defines Kafka, PostgreSQL, the Binance WebSocket producer, and Airflow's init, API server, scheduler, DAG processor, and Triggerer services. It uses Airflow `LocalExecutor`, so Redis is not part of the stack. Compose readiness checks hold the producer until Kafka, the Kafka watcher, and the scheduler are healthy.

Historical ETL runs in Python inside the Airflow task container. It reads the historical batch with a named PostgreSQL cursor and fetches 1,000 rows at a time, then writes valid Silver rows in batches of 500 within one transaction. Invalid rows are logged and skipped; the task records their count and continues. The transaction commits after all rows are examined and the fetched-row count matches ingestion, so database failures roll back the entire Silver write. This bounds application memory for the expected roughly 400,000 candles without adding Spark, PySpark, Java, or a JDBC driver to the stack. The database team's SQL implementation and the historical table definitions are still required before the workflow can run.

## Kafka and persistence notes

- The current Kafka topic is `market.raw.spot.klines`.
- A 24-hour topic-specific retention override was applied earlier and then reverted. The topic currently has no dynamic retention override and uses the broker's default retention configuration.
- The Compose file has no Kafka data volume. `docker compose stop` followed by `docker compose up` preserves the existing Kafka container data; `docker compose down` removes the container, so Kafka topic data is lost. PostgreSQL uses the named `postgres_data` volume and is preserved by normal `down` unless volumes are explicitly removed.
- A previous topic-size query reported about 516,802 bytes (~505 KiB) on 2026-11-25; that was only a snapshot, not a current measurement.

## Review status

A syntax-only AST parse of the seven Python files in `scripts/historical_kline_ingestion/` succeeded before the Python ETL change. No end-to-end historical run has been performed because the SQL files are still TODOs. The full historical workflow is not ready to run yet.

The code review found a correctness issue in `task_03_fetch_klines_to_bronze.py`: previously, any non-empty Binance response could make a missing range appear fetched. The task now checks that each returned candle open time exactly matches the next expected minute, rejects misaligned ranges, and fails if the API response ends before the requested range is complete. This completeness check currently supports **1-minute intervals only**, matching the project's current BTCUSDT configuration; other intervals are rejected explicitly.

The task parameter and result shapes match the SQL TODO contracts. The contracts call out implementation details the database teammate needs: index `batch_id` for the Python ETL batch read; return every batch row, including invalid payloads, so the task can log and count skipped rows; missing-range endpoints must be aligned, contiguous 1-minute candle opens; and batch completion must update exactly one row because the task checks the driver's affected-row count. Batch completion records both the Silver count and invalid-row count, and must mark the batch complete when the ETL task succeeds even if the invalid-row count is nonzero. Skipped payloads remain in Bronze; their candles remain absent from Silver and can be detected by a later recovery run. The Python ETL uses server-side cursor reads and bounded Silver write batches within one all-or-nothing transaction. The invalid-row handling and batch-completion changes have not yet been tested; no end-to-end workflow test has run because the SQL is still TODO-only.

## Next work, in order

1. Have the database teammate implement the historical-only Bronze and batch tables, plus the ordered SQL contracts `005`–`011`.
2. Apply the schema changes to the existing PostgreSQL volume; do not assume the initialization SQL will rerun automatically.
3. Rebuild the Airflow image after the database SQL is ready so it uses the updated Python ETL code and requirements.
4. After SQL is ready, validate the task contracts and exercise initialization, retry/idempotency, overlap with real-time candles, and recovery of internal gaps.
5. Add or update the historical DAG only through its owner/work item. That DAG is deliberately outside the current task-script implementation.
6. Treat processed/anomaly Kafka topics and anomaly detection as a separate follow-up. The real-time path remains unchanged for this historical milestone.
