"""Generate shared Gold features for newly affected closed Silver candles."""

from __future__ import annotations

import logging
from math import isfinite
import os
from pathlib import Path
from typing import Iterable

import pandas as pd

from ml.features.feature_engineering import (
    FEATURE_SET_VERSION,
    LEVEL_COLUMNS,
    MODEL_FEATURES,
    build_features,
)
logger = logging.getLogger(__name__)
SQL_DIRECTORY = Path(
    os.environ.get("SQL_DIRECTORY", Path(__file__).resolve().parents[2] / "database")
)

# Rolling maximum is 60 candles. 250 prior candles also provide a practical
# warm-up for the recursive EMA/MACD indicators without reloading all history.
FEATURE_LOOKBACK_CANDLES = 250
TARGET_CHUNK_SIZE = 10_000


def connect_to_project_database():
    """Open the project DB connection without exposing its URL in logs."""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured for feature generation.")
    import psycopg

    return psycopg.connect(database_url)


def read_required_sql(filename: str) -> str:
    """Read SQL from the shared database directory and reject empty contracts."""
    sql_path = SQL_DIRECTORY / filename
    if not sql_path.is_file():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")
    statement = sql_path.read_text(encoding="utf-8")
    if not any(
        line.strip() and not line.lstrip().startswith("--")
        for line in statement.splitlines()
    ):
        raise RuntimeError(f"{filename} contains no executable SQL.")
    return statement

FEATURE_TO_DB_COLUMN = {
    "SMA_5": "sma_5",
    "SMA_20": "sma_20",
    "EMA_9": "ema_9",
    "EMA_21": "ema_21",
    "MACD": "macd",
    "MACD_signal": "macd_signal",
    "ATR_14": "atr_14",
    "volume_SMA_20": "volume_sma_20",
}


def _target_chunks(targets: Iterable[tuple[str, str, object]]):
    ordered = sorted(
        {(symbol, interval, pd.Timestamp(open_time)) for symbol, interval, open_time in targets},
        key=lambda target: (target[0], target[1], target[2]),
    )
    block: list[tuple[str, str, pd.Timestamp]] = []
    for target in ordered:
        if block and (
            target[0] != block[-1][0]
            or target[1] != block[-1][1]
            or target[2] - block[-1][2] != pd.Timedelta(minutes=1)
            or len(block) >= TARGET_CHUNK_SIZE
        ):
            yield block
            block = []
        block.append(target)
    if block:
        yield block


def _feature_parameters(row: pd.Series) -> dict:
    """Convert one pandas output row into PostgreSQL-safe Python values."""
    parameters = {
        "symbol": row["symbol"],
        "interval": row["interval"],
        "open_time": row["open_time"].to_pydatetime(),
        "feature_set_version": FEATURE_SET_VERSION,
        "open_price": row["open_price"],
        "high_price": row["high_price"],
        "low_price": row["low_price"],
        "close_price": row["close_price"],
        "volume": row["volume"],
        "segment_id": int(row["segment_id"]),
        "gap_before_min": _db_number(row["gap_before_min"]),
        "feature_ready": bool(row["feature_ready"]),
    }
    for feature_name in MODEL_FEATURES + LEVEL_COLUMNS:
        db_column = FEATURE_TO_DB_COLUMN.get(feature_name, feature_name.lower())
        value = row[feature_name]
        if feature_name == "candle_dir":
            parameters[db_column] = int(value) if isfinite(float(value)) else None
        else:
            parameters[db_column] = _db_number(value)
    return parameters


def _db_number(value):
    if pd.isna(value):
        return None
    number = float(value)
    return number if isfinite(number) else None


def _write_target_features(connection, targets: list[tuple[str, str, object]]) -> dict:
    if not targets:
        return {"target_count": 0, "ready_count": 0, "chunks": 0}

    context_sql = read_required_sql("015_select_feature_candles_with_context.sql")
    upsert_sql = read_required_sql("016_upsert_market_features.sql")
    target_set = {
        (symbol, interval, pd.Timestamp(open_time))
        for symbol, interval, open_time in targets
    }
    written = 0
    ready = 0
    chunk_count = 0

    with connection.cursor() as cursor:
        for block in _target_chunks(target_set):
            symbol, interval, first_time = block[0]
            last_time = block[-1][2]
            cursor.execute(
                context_sql,
                {
                    "symbol": symbol,
                    "interval": interval,
                    "start_time": first_time.to_pydatetime(),
                    "end_time": last_time.to_pydatetime(),
                    "lookback_candles": FEATURE_LOOKBACK_CANDLES,
                },
            )
            rows = cursor.fetchall()
            context = pd.DataFrame(
                rows,
                columns=[
                    "symbol", "interval", "open_time", "close_time", "open_price",
                    "high_price", "low_price", "close_price", "volume", "is_closed",
                ],
            )
            if context.empty:
                logger.warning("No closed Silver context found for %s %s %s-%s.", symbol, interval, first_time, last_time)
                continue

            features = build_features(context)
            key_rows = features.apply(
                lambda row: (row["symbol"], row["interval"], pd.Timestamp(row["open_time"])),
                axis=1,
            )
            output = features.loc[key_rows.isin(target_set)]
            if output.empty:
                logger.warning("No target features produced for %s %s %s-%s.", symbol, interval, first_time, last_time)
                continue
            parameters = [_feature_parameters(row) for _, row in output.iterrows()]
            cursor.executemany(upsert_sql, parameters)
            written += len(parameters)
            ready += sum(item["feature_ready"] for item in parameters)
            chunk_count += 1

    return {"target_count": written, "ready_count": ready, "chunks": chunk_count}


def generate_historical_features(batch_id: str | None, etl_result: dict) -> dict:
    """Generate Gold rows for candles inserted by one historical batch."""
    if not batch_id:
        return {**etl_result, "feature_target_count": 0, "feature_ready_count": 0, "status": "no_work"}
    if etl_result.get("batch_id") != batch_id:
        raise ValueError("Historical feature request and Silver ETL result use different batches.")

    connection = connect_to_project_database()
    try:
        targets_sql = read_required_sql("013_select_historical_feature_targets.sql")
        with connection.cursor() as cursor:
            cursor.execute(targets_sql, {"batch_id": batch_id})
            targets = cursor.fetchall()
        result = _write_target_features(connection, targets)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    logger.info(
        "Historical feature generation batch=%s target_rows=%d ready_rows=%d chunks=%d.",
        batch_id, result["target_count"], result["ready_count"], result["chunks"],
    )
    return {
        **etl_result,
        "feature_target_count": result["target_count"],
        "feature_ready_count": result["ready_count"],
        "feature_chunks": result["chunks"],
        "status": "completed",
    }


def generate_realtime_features(raw_event_ids: list[int], etl_result: int) -> dict:
    """Generate Gold rows for closed Kafka events successfully sent through Silver ETL."""
    if not raw_event_ids or not etl_result:
        return {"feature_target_count": 0, "feature_ready_count": 0, "status": "no_work"}

    connection = connect_to_project_database()
    try:
        targets_sql = read_required_sql("014_select_realtime_feature_targets.sql")
        with connection.cursor() as cursor:
            cursor.execute(targets_sql, {"raw_event_ids": raw_event_ids})
            targets = cursor.fetchall()
        result = _write_target_features(connection, targets)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

    logger.info(
        "Real-time feature generation events=%d target_rows=%d ready_rows=%d chunks=%d.",
        len(raw_event_ids), result["target_count"], result["ready_count"], result["chunks"],
    )
    return {
        "feature_target_count": result["target_count"],
        "feature_ready_count": result["ready_count"],
        "feature_chunks": result["chunks"],
        "status": "completed",
    }
