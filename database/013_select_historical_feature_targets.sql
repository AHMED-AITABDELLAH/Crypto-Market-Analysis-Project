-- Closed Silver candles in the historical batch are the feature output set.
SELECT DISTINCT candle.symbol, candle.interval, candle.open_time
FROM bronze.raw_historical_klines AS raw
JOIN silver.candles AS candle
  ON candle.symbol = raw.symbol
 AND candle.interval = raw.interval
 AND candle.open_time = raw.open_time
WHERE raw.batch_id = %(batch_id)s
  AND candle.is_closed = TRUE
ORDER BY candle.symbol, candle.interval, candle.open_time;
