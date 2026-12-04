"""Validate historical Bronze Klines in Python and upsert them into Silver."""

import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from uuid import uuid4

from airflow.sdk import task

from .database import connect_to_project_database, read_required_sql


logger = logging.getLogger(__name__)

# Stream from PostgreSQL in bounded chunks instead of loading the full batch
# into Airflow's memory. Writes are batched, but committed once per full batch.
READ_BATCH_SIZE = 1_000
WRITE_BATCH_SIZE = 500


def _utc_datetime_from_milliseconds(value, field_name):
    """Convert Binance's integer millisecond timestamp to an aware UTC time."""
    try:
        milliseconds = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Kline {field_name} must be an integer millisecond timestamp.") from error

    # Split seconds and milliseconds to avoid precision loss from float math.
    return datetime.fromtimestamp(milliseconds // 1000, tz=timezone.utc).replace(
        microsecond=(milliseconds % 1000) * 1000
    )


def _decimal_value(value, field_name):
    """Parse a Binance decimal string without converting through float."""
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise ValueError(f"Kline {field_name} is not a valid decimal value.") from error
    if not parsed.is_finite():
        raise ValueError(f"Kline {field_name} must be finite.")
    return parsed


def _transform_raw_row(row):
    """Validate one raw Bronze record and map it to the Silver SQL parameters."""
    if len(row) != 4:
        raise ValueError(
            "Historical row SQL must return symbol, interval, open_time, and payload."
        )

    symbol, interval, bronze_open_time, raw_candle = row
    if not isinstance(raw_candle, list) or len(raw_candle) != 12:
        raise ValueError("Historical Bronze payload must be a 12-element Binance Kline array.")
    if not isinstance(bronze_open_time, datetime) or bronze_open_time.tzinfo is None:
        raise ValueError("Historical Bronze open_time must be a timezone-aware timestamp.")

    open_time = _utc_datetime_from_milliseconds(raw_candle[0], "open time")
    close_time = _utc_datetime_from_milliseconds(raw_candle[6], "close time")
    bronze_open_time = bronze_open_time.astimezone(timezone.utc)
    if open_time != bronze_open_time:
        raise ValueError("Kline payload open time does not match its Bronze open_time.")
    if close_time <= open_time:
        raise ValueError("Kline close time must be later than its open time.")

    open_price = _decimal_value(raw_candle[1], "open price")
    high_price = _decimal_value(raw_candle[2], "high price")
    low_price = _decimal_value(raw_candle[3], "low price")
    close_price = _decimal_value(raw_candle[4], "close price")
    volume = _decimal_value(raw_candle[5], "volume")

    if min(open_price, high_price, low_price, close_price) <= 0:
        raise ValueError("Kline prices must be greater than zero.")
    if volume < 0:
        raise ValueError("Kline volume cannot be negative.")
    if high_price < max(open_price, close_price, low_price):
        raise ValueError("Kline high price is below another candle price.")
    if low_price > min(open_price, close_price, high_price):
        raise ValueError("Kline low price is above another candle price.")

    return {
        "symbol": symbol,
        "interval": interval,
        "open_time": open_time,
        "close_time": close_time,
        "open_price": open_price,
        "high_price": high_price,
        "low_price": low_price,
        "close_price": close_price,
        "volume": volume,
        # Historical ranges stop at the latest eligible closed candle.
        "is_closed": True,
    }


@task
def etl_bronze_batch_to_silver(batch_context):
    """Stream, validate, and idempotently upsert one historical Bronze batch.

    A named PostgreSQL cursor fetches bounded pages, while a separate
    connection writes valid candles to Silver in bounded batches inside one
    transaction. The task commits only after every row has been validated and
    written, so a failure rolls back the entire Silver batch. Retrying remains
    safe because Silver is keyed by (symbol, interval, open_time).
    """
    batch_id = batch_context.get("batch_id")
    if not batch_id:
        logger.info("No historical batch to ETL.")
        return {"batch_id": None, "silver_candle_count": 0}
    expected_raw_count = batch_context.get("raw_candle_count")

    select_sql = read_required_sql("009_select_historical_klines_for_python_etl.sql")
    upsert_sql = read_required_sql("010_upsert_historical_candles_to_silver.sql")
    source_database = connect_to_project_database()
    target_database = connect_to_project_database()
    processed_count = 0
    pending = []

    try:
        # A named cursor keeps the result on the PostgreSQL server and lets
        # fetchmany() bound Python memory, even for a large historical batch.
        with source_database.cursor(name=f"historical_etl_{uuid4().hex}") as reader:
            reader.itersize = READ_BATCH_SIZE
            reader.execute(select_sql, {"batch_id": batch_id})

            with target_database.cursor() as writer:
                while True:
                    source_rows = reader.fetchmany(READ_BATCH_SIZE)
                    if not source_rows:
                        break

                    for source_row in source_rows:
                        pending.append(_transform_raw_row(source_row))
                        processed_count += 1

                        if len(pending) == WRITE_BATCH_SIZE:
                            writer.executemany(upsert_sql, pending)
                            pending.clear()

                if pending:
                    writer.executemany(upsert_sql, pending)
                    pending.clear()

        # Finish the read transaction after the server-side cursor is closed.
        source_database.commit()
        if processed_count == 0:
            raise RuntimeError(
                f"Historical batch {batch_id} has no Bronze rows to process."
            )
        if expected_raw_count is not None and processed_count != expected_raw_count:
            raise RuntimeError(
                f"Historical batch {batch_id} contains {processed_count} Bronze row(s), "
                f"but ingestion reported {expected_raw_count}."
            )
        # This is the only commit for the Silver transaction. Any parsing,
        # validation, write, or row-count failure above leaves no partial batch.
        target_database.commit()
    except Exception:
        target_database.rollback()
        source_database.rollback()
        raise
    finally:
        target_database.close()
        source_database.close()

    logger.info(
        "Validated and upserted %d historical candle(s) from batch %s.",
        processed_count,
        batch_id,
    )
    return {"batch_id": batch_id, "silver_candle_count": processed_count}
