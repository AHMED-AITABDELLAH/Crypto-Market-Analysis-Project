-- Load prior ready Gold rows needed by rolling regime and anomaly features.
SELECT
    symbol, interval, open_time, feature_set_version, feature_ready, segment_id,
    return_1m, return_5m, return_15m, return_60m,
    price_to_sma_20 AS "price_to_SMA_20",
    ema_9_to_ema_21,
    ema_9_to_ema_21 AS "EMA_9_to_EMA_21",
    rsi_14 AS "RSI_14", macd_pct AS "MACD_pct",
    macd_signal_pct AS "MACD_signal_pct",
    realized_vol_5m, realized_vol_15m, realized_vol_60m,
    atr_14_pct AS "ATR_14_pct", volume_change, volume_zscore,
    high_low_range, body_size, candle_dir, upper_wick, lower_wick,
    bollinger_width, bollinger_position, close_price, volume
FROM gold.market_features
WHERE symbol = ANY(%(symbols)s)
  AND interval = '1m'
  AND feature_set_version = %(feature_set_version)s
  AND feature_ready = TRUE
  AND open_time >= %(start_time)s
  AND open_time <= %(end_time)s
ORDER BY symbol, open_time;
