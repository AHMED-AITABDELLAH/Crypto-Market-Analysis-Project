"""Read ready Gold feature rows for historical or live anomaly scoring."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SQL_DIRECTORY = Path(
    os.environ.get("SQL_DIRECTORY", Path(__file__).resolve().parents[3] / "database")
)


def load_ready_anomaly_features(
    *,
    symbol: str | None = None,
    start_time=None,
    end_time=None,
    read_only: bool = True,
) -> pd.DataFrame:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured to load Gold features")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Gold feature reads require psycopg") from exc

    statement = (SQL_DIRECTORY / "022_select_ready_features_for_anomaly_detection.sql").read_text(
        encoding="utf-8"
    )
    connection = psycopg.connect(database_url)
    try:
        if read_only:
            connection.execute("SET TRANSACTION READ ONLY")
        with connection.cursor() as cursor:
            cursor.execute(
                statement,
                {
                    "symbol": symbol.strip().upper() if symbol else None,
                    "start_time": start_time,
                    "end_time": end_time,
                },
            )
            result = pd.DataFrame(cursor.fetchall(), columns=[item.name for item in cursor.description])
    finally:
        connection.close()
    if not result.empty:
        result["open_time"] = pd.to_datetime(result["open_time"], utc=True)
    return result

