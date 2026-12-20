-- Read ready feature rows with a few source values needed by rule detectors.
SELECT symbol, interval, open_time, feature_set_version, feature_ready, segment_id,
       volume, close_price, atr_14_pct, high_low_range, body_size,
       return_1m, return_5m, return_15m, return_60m,
       price_to_sma_20 AS "price_to_SMA_20",
       ema_9_to_ema_21 AS "EMA_9_to_EMA_21",
       rsi_14 AS "RSI_14", macd_pct AS "MACD_pct",
       macd_signal_pct AS "MACD_signal_pct",
       realized_vol_5m, realized_vol_15m, realized_vol_60m,
       atr_14_pct AS "ATR_14_pct", volume_change, volume_zscore, candle_dir,
       upper_wick, lower_wick, bollinger_width, bollinger_position
FROM gold.market_features
WHERE interval = '1m'
  AND feature_set_version = 'v1'
  AND feature_ready = TRUE
  AND (%(symbol)s::text IS NULL OR symbol = %(symbol)s)
  AND (%(start_time)s::timestamptz IS NULL OR open_time >= %(start_time)s)
  AND (%(end_time)s::timestamptz IS NULL OR open_time <= %(end_time)s)
ORDER BY symbol, open_time;
