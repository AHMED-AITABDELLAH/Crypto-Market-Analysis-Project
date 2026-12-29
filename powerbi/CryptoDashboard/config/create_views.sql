CREATE OR REPLACE VIEW public.bi_market AS
SELECT c.symbol, c.open_time AT TIME ZONE 'UTC' AS open_time, c.open_price::double precision AS open_price, c.high_price::double precision AS high_price, c.low_price::double precision AS low_price, c.close_price::double precision AS close_price, c.volume::double precision AS volume, f.sma_20, f.ema_9, f.rsi_14, f.macd, f.atr_14, f.bollinger_position, f.volume_zscore, f.realized_vol_15m FROM silver.candles c LEFT JOIN gold.market_features f ON f.symbol=c.symbol AND f.interval=c.interval AND f.open_time=c.open_time AND f.feature_set_version='v1' WHERE c.is_closed AND c.interval='1m' AND c.open_time > (SELECT MAX(open_time) FROM silver.candles WHERE interval='1m' AND is_closed) - INTERVAL '24 hours';

CREATE OR REPLACE VIEW public.bi_predictions AS
SELECT symbol, open_time AT TIME ZONE 'UTC' AS open_time, model_name, model_version, prediction, prediction_value, confidence, predicted_at AT TIME ZONE 'UTC' AS predicted_at FROM gold.market_predictions WHERE scoring_context='live' AND open_time > (SELECT MAX(open_time) FROM silver.candles WHERE interval='1m' AND is_closed) - INTERVAL '24 hours';

CREATE OR REPLACE VIEW public.bi_anomalies AS
SELECT symbol, open_time AT TIME ZONE 'UTC' AS open_time, anomaly_score, reason, detected_at AT TIME ZONE 'UTC' AS detected_at FROM gold.market_anomalies WHERE scoring_context='live' AND open_time > (SELECT MAX(open_time) FROM silver.candles WHERE interval='1m' AND is_closed) - INTERVAL '24 hours';

CREATE OR REPLACE VIEW public.bi_symbols AS
SELECT DISTINCT symbol FROM silver.candles;

