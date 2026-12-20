"""Idempotent PostgreSQL writer for historical test/live model predictions."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


SQL_DIRECTORY = Path(
    os.environ.get("SQL_DIRECTORY", Path(__file__).resolve().parents[2] / "database")
)


def write_market_predictions(records: Iterable[dict]) -> int:
    """Upsert prediction rows, preserving caller-supplied context and lineage."""
    rows = list(records)
    if not rows:
        return 0
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured to persist predictions")
    sql_path = SQL_DIRECTORY / "020_upsert_market_prediction.sql"
    statement = sql_path.read_text(encoding="utf-8")
    import psycopg

    connection = psycopg.connect(database_url)
    try:
        with connection.cursor() as cursor:
            cursor.executemany(statement, rows)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return len(rows)
