# Gold Layer and Feature Generation

## Responsibility and data flow

The Gold layer contains reusable, versioned analytical features derived from validated Silver candles. It keeps model inputs separate from any future targets, predictions, or anomaly outputs.

```mermaid
flowchart LR
    B[Bronze: original Binance events] --> S[Silver: validated closed candles]
    S --> H[Historical feature task]
    S --> R[Real-time feature task]
    H --> F[Shared feature_engineering.py]
    R --> F
    F --> G[gold.market_features]
    G --> P[gold.market_predictions]
    G --> A[gold.market_anomalies]
```

- **Bronze** retains original WebSocket events and historical REST payloads.
- **Silver** is the canonical, structured `silver.candles` table. Feature generation reads only `is_closed = TRUE` rows and v1 supports only `interval = '1m'`.
- **Gold** stores the shared feature set and existing model output tables. It does not store labels in the feature table.

## Gold tables

### `gold.market_features`

One row per `(symbol, interval, open_time, feature_set_version)`. The additional version key permits a future feature version to coexist with v1. A foreign key ties each feature record to its Silver candle; deleting that Silver row cascades to its features. Indexes support latest-candle and ready-feature scans.

The row retains the source OHLCV values, `segment_id`, `gap_before_min`, `feature_ready`, and `generated_at`, as well as the columns listed in [feature-definitions.md](feature-definitions.md). Price-level reference columns are stored for dashboards and inspection; `MODEL_FEATURES` in the shared module defines the model inputs.

### `gold.market_predictions` and `gold.market_anomalies`

These tables already exist in the database initializer. They store model outputs with model name/version and feature-set lineage and reference a feature row. They are not written by the feature-generation job.

### Labels

The available feature documentation and handoff do not define a direction or volatility label formula and horizon. No label table is created. The team must agree on the target definition and horizon before labels are added; labels must remain separate from model inputs.

## Feature definitions

Feature set version is `v1`. The supported inputs and formulas are documented in [feature-definitions.md](feature-definitions.md). The implementation stores all documented price-level and scale-free features. It does not fit preprocessing, create labels, or read future candles.

Each calculation is sorted by symbol and `open_time`. Missing minutes are not filled: a gap starts a new segment, rolling calculations restart within that segment, and `gap_before_min` records the elapsed minutes. Warm-up and mathematically undefined values are stored as SQL `NULL`; a row is `feature_ready` only if every model feature is finite.

## Reusable execution job

Feature calculations live in `ml/features/feature_engineering.py`, and the reusable database job lives in `ml/features/generate_features.py`. The existing `scripts/feature_generation/generate_features.py` module is a thin compatibility entry point. The job:

1. Resolves target candle keys from the historical batch's Bronze records or the real-time task's Bronze event IDs, joined to successfully written closed Silver candles.
2. Groups target candles into contiguous 1-minute ranges, splits long ranges into chunks, and fetches only each affected window plus 250 preceding closed candles.
3. Calls the shared `build_features()` implementation. It does not duplicate indicator formulas.
4. Writes only target keys to `gold.market_features` with `feature_set_version = 'v1'`.
5. Commits the batch together. On failure it rolls back and raises, allowing Airflow retries.

The 250-candle context covers the longest finite feature window (60 returns) and provides a practical warm-up for recursive EMA/MACD values. Recursive EMA indicators have an unbounded mathematical history, so this bounded context is an approximation to calculating from the beginning of a continuous series. Increasing the warm-up or persisting EMA state can be decided if exact long-history parity becomes a requirement. Feature values are deterministic for a given input window and are computed with past-only data.

The upsert key prevents duplicates. A ready record cannot be replaced by an incomplete rerun; a later ready calculation may replace an earlier incomplete record. It does not overwrite timestamps outside the target set with recalculated context rows.

## Airflow integration

### Historical DAG

`historical_kline_ingestion` remains manually triggered (`schedule=None`, `catchup=False`, `max_active_runs=1`). Its order is now:

1. Prepare execution context.
2. Find missing ranges.
3. Fetch historical candles into Bronze.
4. Validate and upsert the batch into Silver.
5. Run `feature_generation_task` for the Silver candles associated with the historical batch.
6. Mark the batch complete.

Because batch completion consumes the feature task's XCom result, the batch is not marked complete if Gold generation fails. A run with no historical gap produces no feature work and completes through the existing no-work path.

### Real-time DAG

`realtime_kline_ingestion` remains event-driven by the existing Kafka `AssetWatcher`. It still filters for closed Binance events before task execution; no WebSocket loop was added to an Airflow task. Its chain is now validate → store Bronze → ETL Silver → `feature_generation_task`. The feature task receives only the event IDs from that DAG run and uses earlier Silver rows only as calculation context.

## Migration and operations

`database/012_gold_market_features.sql` is an idempotent schema migration. `database/013`–`016` hold the historical target query, real-time target query, context query, and idempotent upsert used by the job. The Compose Airflow init service applies `001_initialize_database.sql` followed by `012_gold_market_features.sql` on startup, so an existing PostgreSQL volume also receives the migration. The Airflow services mount `ml/`, `scripts/`, and `database/`, and Airflow requirements include pandas and NumPy for the shared feature implementation.

For a database that is already running, apply the migration from the project root:

```powershell
Get-Content database/012_gold_market_features.sql -Raw | docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

Start the stack (including Airflow) with:

```powershell
docker compose --profile airflow up --build -d
```

Trigger the historical workflow from the Airflow UI or CLI:

```powershell
docker compose exec airflow-scheduler airflow dags trigger historical_kline_ingestion
```

The real-time DAG is event-driven. With the Compose stack running, closed events arriving on `market.raw.spot.klines` trigger it automatically.

Inspect Gold output in PostgreSQL:

```powershell
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT symbol, interval, count(*) AS rows, count(*) FILTER (WHERE feature_ready) AS ready_rows FROM gold.market_features GROUP BY symbol, interval ORDER BY symbol, interval"'
```

## Assumptions and decisions

- Feature set v1 remains limited to closed 1-minute candles.
- No direction or volatility label definition or horizon is agreed in the inspected documentation; no targets are created.
- The 250-candle EMA/MACD warm-up bounds database reads, but does not exactly reproduce an EMA recursively seeded at the start of a very long uninterrupted series. Persisted EMA state or a longer/full-segment recomputation remains a team decision if exact parity is required.
- SQL migration execution, Docker image build, and live historical/real-time DAG runs require a working Docker/PostgreSQL environment and were not implied by unit tests.
