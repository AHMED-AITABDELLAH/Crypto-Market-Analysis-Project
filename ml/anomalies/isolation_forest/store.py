"""Idempotent persistence for model anomaly events."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

SQL_DIRECTORY = Path(
    os.environ.get("SQL_DIRECTORY", Path(__file__).resolve().parents[3] / "database")
)


def write_market_anomalies(records: Iterable[dict]) -> int:
    rows = list(records)
    if not rows:
        return 0
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be configured to persist anomalies")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Anomaly writes require psycopg") from exc
    statement = (SQL_DIRECTORY / "021_upsert_market_anomaly.sql").read_text(encoding="utf-8")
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
