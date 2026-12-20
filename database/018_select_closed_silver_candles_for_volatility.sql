-- Read the closed Silver close prices needed to construct 15 future returns.
SELECT symbol, interval, open_time, close_price, is_closed
FROM silver.candles
WHERE interval = '1m'
  AND is_closed = TRUE
  AND symbol = ANY(%(symbols)s::text[])
  AND open_time >= %(start_time)s
  AND open_time <= %(end_time)s
ORDER BY symbol, open_time;
