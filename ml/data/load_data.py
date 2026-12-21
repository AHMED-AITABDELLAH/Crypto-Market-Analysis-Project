"""Load ready-to-use market features from PostgreSQL."""

from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import create_engine, text

from ml.features.feature_engineering import MODEL_FEATURES

# The Gold table stores snake_case columns; select them under the CamelCase
# MODEL_FEATURES names so training and live scoring share one convention.
_FEATURE_SELECT = ", ".join(
    f"{name.lower()} AS {name}" if name.lower() != name else name
    for name in MODEL_FEATURES
)


def load_market_features(symbols: list[str] | None = None) -> pd.DataFrame:
    """Load ready v1 feature rows, ordered by symbol and time."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set to load market features")

    query = f"""SELECT symbol, open_time, open_price, high_price, low_price,
                      close_price, volume, {_FEATURE_SELECT}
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
