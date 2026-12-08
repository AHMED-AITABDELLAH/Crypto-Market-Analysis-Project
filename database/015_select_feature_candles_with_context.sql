-- Include a bounded rolling warm-up plus the affected output window.
-- The feature job groups target keys into contiguous ranges before this query.
WITH previous_candles AS (
    SELECT symbol, interval, open_time, close_time, open_price, high_price,
           low_price, close_price, volume, is_closed
    FROM silver.candles
    WHERE symbol = %(symbol)s
      AND interval = %(interval)s
      AND is_closed = TRUE
      AND open_time < %(start_time)s
    ORDER BY open_time DESC
    LIMIT %(lookback_candles)s
), target_window AS (
    SELECT symbol, interval, open_time, close_time, open_price, high_price,
           low_price, close_price, volume, is_closed
    FROM silver.candles
    WHERE symbol = %(symbol)s
      AND interval = %(interval)s
      AND is_closed = TRUE
      AND open_time >= %(start_time)s
      AND open_time <= %(end_time)s
)
SELECT *
FROM (
    SELECT * FROM previous_candles
    UNION ALL
    SELECT * FROM target_window
) AS candles
ORDER BY symbol, open_time;
