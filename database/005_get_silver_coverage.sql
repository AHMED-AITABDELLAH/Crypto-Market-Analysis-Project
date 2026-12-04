-- Return one summary row even when requested coverage has no candles.
SELECT
    %(symbol)s::text AS symbol,
    %(interval)s::text AS interval,
    MIN(open_time) AS earliest_open_time,
    MAX(open_time) AS latest_open_time,
    COUNT(*) AS candle_count
FROM silver.candles
WHERE symbol = %(symbol)s
  AND interval = %(interval)s
  AND is_closed = TRUE
  AND open_time >= %(coverage_start)s
  AND open_time <= %(target_end)s;
