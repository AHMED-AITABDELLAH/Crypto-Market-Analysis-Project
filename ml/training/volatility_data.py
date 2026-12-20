"""Read the existing Gold v1 features and closed Silver candles for training."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ml.targets.volatility import VOLATILITY_HORIZON_MINUTES

SQL_DIRECTORY = Path(
    os.environ.get("SQL_DIRECTORY", Path(__file__).resolve().parents[2] / "database")
)


def _read_required_sql(filename: str) -> str:
    sql_path = SQL_DIRECTORY / filename
    if not sql_path.is_file():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")
    statement = sql_path.read_text(encoding="utf-8")
    if not any(line.strip() and not line.lstrip().startswith("--") for line in statement.splitlines()):
        raise RuntimeError(f"{filename} contains no executable SQL")
    return statement


def _frame_from_cursor(cursor) -> pd.DataFrame:
    rows = cursor.fetchall()
    columns = [description.name for description in cursor.description]
    return pd.DataFrame(rows, columns=columns)


def load_volatility_training_frames(
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read eligible features and the Silver close-price context in read-only mode."""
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
            cursor.execute(
                _read_required_sql("017_select_ready_volatility_features.sql"),
                {"symbols": symbols},
            )
            features = _frame_from_cursor(cursor)
            if features.empty:
                return features, pd.DataFrame(
                    columns=["symbol", "interval", "open_time", "close_price", "is_closed"]
                )

            features["open_time"] = pd.to_datetime(features["open_time"], utc=True)
            symbols_in_data = sorted(features["symbol"].astype(str).unique().tolist())
            start_time = features["open_time"].min().to_pydatetime()
            end_time = (
                features["open_time"].max()
                + pd.Timedelta(minutes=VOLATILITY_HORIZON_MINUTES)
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
