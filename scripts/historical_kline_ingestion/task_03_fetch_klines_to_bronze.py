"""Fetch missing Binance REST Klines and store raw candles in historical Bronze."""

import json
import logging
import os
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from airflow.sdk import task
from psycopg.types.json import Jsonb

from services.database.connection import connect_to_project_database, read_required_sql


logger = logging.getLogger(__name__)
KLINE_API_PATH = "/api/v3/klines"
MAX_KLINES_PER_REQUEST = 1000
MAX_HTTP_ATTEMPTS = 5
ONE_MINUTE_MS = 60_000


def _utc_milliseconds(value, field_name):
    """Convert an aware ISO timestamp into Binance's millisecond parameter."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone.")
    return int(parsed.astimezone(timezone.utc).timestamp() * 1000)


def _fetch_page(symbol, interval, start_ms, end_ms):
    """Fetch one REST page, retrying transient network and rate-limit errors."""
    base_url = os.environ.get(
        "BINANCE_REST_BASE_URL", "https://api.binance.com"
    ).rstrip("/")
    query = urlencode(
        {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": MAX_KLINES_PER_REQUEST,
        }
    )
    request = Request(
        f"{base_url}{KLINE_API_PATH}?{query}",
        headers={"User-Agent": "crypto-market-analysis-historical-ingestion/1.0"},
    )

    for attempt in range(MAX_HTTP_ATTEMPTS):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, list):
                raise ValueError("Binance Kline API returned a non-list response.")
            return payload
        except HTTPError as error:
            retryable = error.code in {418, 429} or 500 <= error.code < 600
            if not retryable or attempt == MAX_HTTP_ATTEMPTS - 1:
                raise
            retry_after = error.headers.get("Retry-After")
            try:
                delay = min(float(retry_after), 60) if retry_after else 2 ** attempt
            except ValueError:
                delay = 2 ** attempt
            logger.warning(
                "Binance returned HTTP %s; retrying in %s second(s).",
                error.code,
                delay,
            )
            time.sleep(delay)
        except URLError:
            if attempt == MAX_HTTP_ATTEMPTS - 1:
                raise
            delay = 2 ** attempt
            logger.warning("Binance request failed; retrying in %s second(s).", delay)
            time.sleep(delay)

    return []


@task
def fetch_klines_to_bronze(execution_context, gap_context):
    """Fetch each missing 1m range and write one original REST array per Bronze row.

    The task reuses execution_context.execution_id on retries. Bronze uniqueness
    is based on the candle identity, while batch_id identifies which ETL batch
    should process those raw rows. It verifies every expected minute is present
    before the batch can be marked complete by a downstream task.
    """
    ranges = gap_context.get("missing_ranges", [])
    batch_id = execution_context["execution_id"]
    if gap_context.get("execution_id") != batch_id:
        raise ValueError("Execution and gap contexts do not belong to the same run.")
    unsupported_intervals = sorted(
        {missing_range["interval"] for missing_range in ranges} - {"1m"}
    )
    if unsupported_intervals:
        raise ValueError(
            "Historical completeness checking currently supports only 1m candles; "
            "unsupported: " + ", ".join(unsupported_intervals)
        )
    if not ranges:
        logger.info("No historical gaps found; no Bronze records to fetch.")
        return {"batch_id": None, "raw_candle_count": 0}

    create_batch_sql = read_required_sql("007_create_historical_batch.sql")
    insert_candle_sql = read_required_sql("008_insert_historical_klines.sql")
    database = connect_to_project_database()
    fetched_count = 0
    page_count = 0
    try:
        with database.cursor() as cursor:
            cursor.execute(
                create_batch_sql,
                {
                    "batch_id": batch_id,
                    "execution_mode": execution_context["execution_mode"],
                    "coverage_start": execution_context["coverage_start"],
                    "target_end": max(
                        pair["target_end"] for pair in execution_context["pairs"]
                    ),
                    "created_at": datetime.now(timezone.utc),
                },
            )
            if cursor.fetchone() is None:
                raise RuntimeError("Historical batch SQL did not return a batch ID.")
        database.commit()

        with database.cursor() as cursor:
            for missing_range in ranges:
                next_start_ms = _utc_milliseconds(
                    missing_range["missing_start"], "missing_start"
                )
                end_ms = _utc_milliseconds(missing_range["missing_end"], "missing_end")
                if next_start_ms > end_ms:
                    raise ValueError("Database gap range start must not be after its end.")
                if (end_ms - next_start_ms) % ONE_MINUTE_MS:
                    raise ValueError(
                        "Database gap range endpoints must align to 1-minute candle opens."
                    )
                expected_open_ms = next_start_ms
                range_fetched_count = 0

                while expected_open_ms <= end_ms:
                    page = _fetch_page(
                        missing_range["symbol"],
                        missing_range["interval"],
                        expected_open_ms,
                        end_ms,
                    )
                    if not page:
                        break

                    inserts = []
                    last_open_time_ms = None
                    for raw_candle in page:
                        if not isinstance(raw_candle, list) or len(raw_candle) != 12:
                            raise ValueError("Binance returned a malformed Kline array.")
                        open_time_ms = int(raw_candle[0])
                        # Require an exact, ordered minute sequence. This catches
                        # missing, repeated, or out-of-order candles in the API page.
                        if open_time_ms > end_ms:
                            break
                        if open_time_ms != expected_open_ms:
                            raise RuntimeError(
                                "Binance Kline sequence is incomplete: expected "
                                f"open time {expected_open_ms}, received {open_time_ms}."
                            )
                        inserts.append(
                            {
                                "batch_id": batch_id,
                                "symbol": missing_range["symbol"],
                                "interval": missing_range["interval"],
                                "open_time": datetime.fromtimestamp(
                                    open_time_ms / 1000, tz=timezone.utc
                                ),
                                "payload": Jsonb(raw_candle),
                                "ingestion_time": datetime.now(timezone.utc),
                            }
                        )
                        last_open_time_ms = open_time_ms
                        expected_open_ms += ONE_MINUTE_MS

                    if inserts:
                        cursor.executemany(insert_candle_sql, inserts)
                        database.commit()
                        fetched_count += len(inserts)
                        range_fetched_count += len(inserts)
                        page_count += 1

                    if expected_open_ms > end_ms:
                        break
                    if last_open_time_ms is None or len(page) < MAX_KLINES_PER_REQUEST:
                        break

                if expected_open_ms <= end_ms:
                    raise RuntimeError(
                        "Binance did not return the complete missing range; "
                        f"next expected candle open time is {expected_open_ms} for "
                        f"{missing_range['symbol']} {missing_range['interval']} "
                        f"{missing_range['missing_start']} to "
                        f"{missing_range['missing_end']}."
                    )
                if range_fetched_count == 0:
                    raise RuntimeError("Binance returned no candles for a missing range.")
    except Exception:
        database.rollback()
        raise
    finally:
        database.close()

    logger.info(
        "Stored %d raw historical candle(s) in %d API page(s), batch=%s.",
        fetched_count,
        page_count,
        batch_id,
    )
    return {
        "batch_id": batch_id,
        "raw_candle_count": fetched_count,
        "api_page_count": page_count,
    }
