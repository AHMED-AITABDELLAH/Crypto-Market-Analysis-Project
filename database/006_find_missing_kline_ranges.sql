-- Group consecutive missing 1m candle opens into inclusive ranges. The
-- historical fetch task currently validates completeness for 1m candles.
WITH expected AS (
    SELECT open_time
    FROM generate_series(
        %(coverage_start)s::timestamptz,
        %(target_end)s::timestamptz,
        INTERVAL '1 minute'
    ) AS series(open_time)
), missing AS (
    SELECT expected.open_time
    FROM expected
    LEFT JOIN silver.candles AS candle
      ON candle.symbol = %(symbol)s
     AND candle.interval = %(interval)s
     AND candle.open_time = expected.open_time
     AND candle.is_closed = TRUE
    WHERE candle.open_time IS NULL
), islands AS (
    SELECT
        open_time,
        open_time - ROW_NUMBER() OVER (ORDER BY open_time) * INTERVAL '1 minute' AS island_key
    FROM missing
)
SELECT
    %(symbol)s::text AS symbol,
    %(interval)s::text AS interval,
    MIN(open_time) AS missing_start,
    MAX(open_time) AS missing_end
FROM islands
GROUP BY island_key
ORDER BY missing_start;
