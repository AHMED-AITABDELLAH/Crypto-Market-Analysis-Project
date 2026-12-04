INSERT INTO bronze.historical_ingestion_batches (
    batch_id, execution_mode, coverage_start, target_end, created_at
)
VALUES (
    %(batch_id)s, %(execution_mode)s, %(coverage_start)s,
    %(target_end)s, %(created_at)s
)
ON CONFLICT (batch_id)
DO UPDATE SET batch_id = EXCLUDED.batch_id
RETURNING batch_id;
