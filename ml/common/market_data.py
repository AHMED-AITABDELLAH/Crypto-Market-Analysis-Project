"""Read the shared Gold feature rows and matching closed Silver candles."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SQL_DIRECTORY = Path(os.environ.get("SQL_DIRECTORY", REPO_ROOT / "database"))
MAX_LABEL_HORIZON_MINUTES = 15


def _read_required_sql(filename: str) -> str:
    path = SQL_DIRECTORY / filename
    if not path.is_file():
        raise FileNotFoundError(f"SQL file not found: {path}")
    return path.read_text(encoding="utf-8")


def _frame_from_cursor(cursor) -> pd.DataFrame:
    return pd.DataFrame(cursor.fetchall(), columns=[item.name for item in cursor.description])


def load_training_frames(
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load current Gold v1 features and up to 15 future closed Silver candles.

    The SQL is read-only and shared by direction and volatility training. Regime
    training uses only the Gold feature frame returned by this function.
    """
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured to load Gold training rows")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Database training reads require psycopg") from exc

    connection = psycopg.connect(database_url)
    try:
        connection.execute("SET TRANSACTION READ ONLY")
        with connection.cursor() as cursor:
            cursor.execute(_read_required_sql("017_select_ready_volatility_features.sql"), {"symbols": symbols})
            features = _frame_from_cursor(cursor)
            if features.empty:
                return features, pd.DataFrame(
                    columns=["symbol", "interval", "open_time", "close_price", "is_closed"]
                )
            features["open_time"] = pd.to_datetime(features["open_time"], utc=True)
            symbols_in_data = sorted(features["symbol"].astype(str).unique().tolist())
            start_time = features["open_time"].min().to_pydatetime()
            end_time = (
                features["open_time"].max() + pd.Timedelta(minutes=MAX_LABEL_HORIZON_MINUTES)
            ).to_pydatetime()
            cursor.execute(
                _read_required_sql("018_select_closed_silver_candles_for_volatility.sql"),
                {
                    "symbols": symbols_in_data,
                    "start_time": start_time,
                    "end_time": end_time,
                },
            )
            candles = _frame_from_cursor(cursor)
    finally:
        connection.close()
    return features, candles
