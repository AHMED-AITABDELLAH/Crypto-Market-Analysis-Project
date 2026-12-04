UPDATE bronze.historical_ingestion_batches
SET status = 'completed',
    completed_at = %(completed_at)s,
    silver_candle_count = %(silver_candle_count)s,
    invalid_candle_count = %(invalid_candle_count)s
WHERE batch_id = %(batch_id)s;
