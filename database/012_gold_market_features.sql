-- Ensure the Gold v1 feature table exists on new and existing databases.
-- The table definition intentionally matches the one in 001_initialize_database.sql.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.market_features (
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL CHECK (interval = '1m'),
    open_time TIMESTAMPTZ NOT NULL,
    feature_set_version TEXT NOT NULL,
    open_price NUMERIC NOT NULL,
    high_price NUMERIC NOT NULL,
    low_price NUMERIC NOT NULL,
    close_price NUMERIC NOT NULL,
    volume NUMERIC NOT NULL,
    segment_id INTEGER NOT NULL CHECK (segment_id >= 1),
    gap_before_min DOUBLE PRECISION,
    feature_ready BOOLEAN NOT NULL,
    return_1m DOUBLE PRECISION,
    return_5m DOUBLE PRECISION,
    return_15m DOUBLE PRECISION,
    return_60m DOUBLE PRECISION,
    sma_5 DOUBLE PRECISION,
    sma_20 DOUBLE PRECISION,
    ema_9 DOUBLE PRECISION,
    ema_21 DOUBLE PRECISION,
    price_to_sma_20 DOUBLE PRECISION,
    ema_9_to_ema_21 DOUBLE PRECISION,
    rsi_14 DOUBLE PRECISION,
    macd DOUBLE PRECISION,
    macd_signal DOUBLE PRECISION,
    macd_pct DOUBLE PRECISION,
    macd_signal_pct DOUBLE PRECISION,
    realized_vol_5m DOUBLE PRECISION,
    realized_vol_15m DOUBLE PRECISION,
    realized_vol_60m DOUBLE PRECISION,
    atr_14 DOUBLE PRECISION,
    atr_14_pct DOUBLE PRECISION,
    volume_change DOUBLE PRECISION,
    volume_sma_20 DOUBLE PRECISION,
    volume_zscore DOUBLE PRECISION,
    high_low_range DOUBLE PRECISION,
    body_size DOUBLE PRECISION,
    candle_dir SMALLINT CHECK (candle_dir IN (-1, 0, 1)),
    upper_wick DOUBLE PRECISION,
    lower_wick DOUBLE PRECISION,
    bollinger_width DOUBLE PRECISION,
    bollinger_position DOUBLE PRECISION,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, interval, open_time, feature_set_version),
    CONSTRAINT fk_market_features_silver_candle
        FOREIGN KEY (symbol, interval, open_time)
        REFERENCES silver.candles (symbol, interval, open_time)
        ON DELETE CASCADE,
    CONSTRAINT ck_market_features_gap
        CHECK (gap_before_min IS NULL OR gap_before_min > 1)
);

CREATE INDEX IF NOT EXISTS idx_market_features_symbol_time
    ON gold.market_features (symbol, open_time DESC);
CREATE INDEX IF NOT EXISTS idx_market_features_ready
    ON gold.market_features (feature_set_version, symbol, open_time DESC)
    WHERE feature_ready;
