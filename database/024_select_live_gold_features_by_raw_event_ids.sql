-- Find the Gold rows corresponding to the closed Kafka events handled by one
-- real-time DAG run. Only feature-ready rows can be sent to model inference.
SELECT
    feature.symbol,
    feature.interval,
    feature.open_time,
    feature.feature_set_version,
    feature.return_1m,
    feature.return_5m,
    feature.return_15m,
    feature.return_60m,
    feature.price_to_sma_20 AS "price_to_SMA_20",
    feature.ema_9_to_ema_21,
    feature.ema_9_to_ema_21 AS "EMA_9_to_EMA_21",
    feature.rsi_14 AS "RSI_14",
    feature.macd_pct AS "MACD_pct",
    feature.macd_signal_pct AS "MACD_signal_pct",
    feature.realized_vol_5m,
    feature.realized_vol_15m,
    feature.realized_vol_60m,
    feature.atr_14_pct AS "ATR_14_pct",
    feature.volume_change,
    feature.volume_zscore,
    feature.high_low_range,
    feature.body_size,
    feature.candle_dir,
    feature.upper_wick,
    feature.lower_wick,
    feature.bollinger_width,
    feature.bollinger_position,
    feature.close_price
FROM bronze.raw_market_events AS raw_event
JOIN gold.market_features AS feature
  ON feature.symbol = upper(raw_event.payload ->> 's')
 AND feature.interval = raw_event.payload -> 'k' ->> 'i'
 AND feature.open_time = to_timestamp(
        (raw_event.payload -> 'k' ->> 't')::double precision / 1000.0
     )
WHERE raw_event.id = ANY(%(raw_event_ids)s)
  AND feature.feature_set_version = %(feature_set_version)s
  AND feature.feature_ready = TRUE
  AND (raw_event.payload -> 'k' ->> 'x')::boolean = TRUE
ORDER BY feature.symbol, feature.interval, feature.open_time;
