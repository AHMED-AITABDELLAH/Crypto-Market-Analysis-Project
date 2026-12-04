SELECT symbol, interval, open_time, payload
FROM bronze.raw_historical_klines
WHERE batch_id = %(batch_id)s
ORDER BY symbol, interval, open_time;
