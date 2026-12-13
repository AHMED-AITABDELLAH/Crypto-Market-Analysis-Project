-- Resolve successfully ETL'd, closed Kafka events into their Silver candle keys.
SELECT DISTINCT candle.symbol, candle.interval, candle.open_time
FROM bronze.raw_market_events AS raw
JOIN silver.candles AS candle
  ON candle.symbol = UPPER(raw.payload->>'s')
 AND candle.interval = raw.payload #>> '{k,i}'
 AND candle.open_time = to_timestamp((raw.payload #>> '{k,t}')::numeric / 1000.0)
WHERE raw.id = ANY(%(raw_event_ids)s::bigint[])
  AND raw.payload #>> '{k,x}' = 'true'
  AND raw.payload #>> '{k,i}' = '1m'
  AND candle.is_closed = TRUE
ORDER BY candle.symbol, candle.interval, candle.open_time;
