"""Load ready-to-use market features from PostgreSQL."""

from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import create_engine, text


def load_market_features(symbols: list[str] | None = None) -> pd.DataFrame:
    """Load ready v1 feature rows, ordered by symbol and time."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set to load market features")

    query = """SELECT symbol, open_time, open_price, high_price, low_price,
                      close_price, volume, return_1m, return_5m, return_15m,
                      return_60m, price_to_sma_20, ema_9_to_ema_21, rsi_14,
                      macd_pct, macd_signal_pct, realized_vol_5m,
                      realized_vol_15m, realized_vol_60m, atr_14_pct,
                      volume_change, volume_zscore, high_low_range, body_size,
                      candle_dir, upper_wick, lower_wick, bollinger_width,
                      bollinger_position
               FROM gold.market_features
               WHERE feature_ready = TRUE AND feature_set_version = 'v1'"""
    params: dict[str, object] = {}
    if symbols:
        query += " AND symbol = ANY(:symbols)"
        params["symbols"] = [item.strip().upper() for item in symbols if item.strip()]
    query += " ORDER BY symbol, open_time"

    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            return pd.read_sql(text(query), connection, params=params)
    finally:
        engine.dispose()
