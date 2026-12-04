INSERT INTO bronze.raw_historical_klines (
    batch_id, symbol, interval, open_time, payload, ingestion_time
)
VALUES (
    %(batch_id)s, %(symbol)s, %(interval)s, %(open_time)s,
    %(payload)s, %(ingestion_time)s
)
ON CONFLICT (symbol, interval, open_time)
DO UPDATE SET
    batch_id = EXCLUDED.batch_id,
    payload = EXCLUDED.payload,
    ingestion_time = EXCLUDED.ingestion_time;
