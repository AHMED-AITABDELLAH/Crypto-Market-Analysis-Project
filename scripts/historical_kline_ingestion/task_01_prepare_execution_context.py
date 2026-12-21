"""Prepare the settings and Silver coverage context for historical Klines."""

import logging
import os
import uuid
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from airflow.sdk import task

from services.database.connection import connect_to_project_database, read_required_sql


logger = logging.getLogger(__name__)

# Fixed-length Binance intervals. Weekly and monthly boundaries need calendar
# handling and are listed separately below.
FIXED_INTERVAL_SECONDS = {
    "1m": 60,
    "3m": 3 * 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "2h": 2 * 60 * 60,
    "4h": 4 * 60 * 60,
    "6h": 6 * 60 * 60,
    "8h": 8 * 60 * 60,
    "12h": 12 * 60 * 60,
    "1d": 24 * 60 * 60,
    "3d": 3 * 24 * 60 * 60,
}
SUPPORTED_INTERVALS = {*FIXED_INTERVAL_SECONDS, "1w", "1M"}


def _configured_value(name, default=""):
    """Read a setting from the live-mounted project .env, then process env.

    Docker copies environment variables into a container at creation time.
    Reading the mounted file on each task run makes later host edits visible
    without restarting the Airflow services.
    """
    env_file = Path(os.environ.get("PROJECT_ENV_FILE", "/opt/airflow/project.env"))
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, separator, value = stripped.partition("=")
            if separator and key.strip() == name:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                    value = value[1:-1]
                return value
    return os.environ.get(name, default)


def _comma_separated_setting(name, default):
    """Read a non-empty setting from the project config or process env."""
    raw_values = _configured_value(name, default)
    values = [value.strip() for value in raw_values.split(",") if value.strip()]
    if name == "KLINE_SYMBOLS":
        values = [value.upper() for value in values]
    values = list(dict.fromkeys(values))
    if not values:
        raise ValueError(f"{name} must contain at least one value.")
    return values


def _coverage_start_date(override=None):
    """Use an explicit task override, live config date, or January 1 UTC."""
    if override is None:
        configured = _configured_value("KLINE_COVERAGE_START_DATE").strip()
    else:
        configured = str(override).strip()
    if not configured:
        return date(datetime.now(timezone.utc).year, 1, 1)
    try:
        return date.fromisoformat(configured)
    except ValueError as error:
        raise ValueError(
            "KLINE_COVERAGE_START_DATE must use YYYY-MM-DD format."
        ) from error


def _previous_month_start(value):
    """Return the first UTC instant of the month before value's month."""
    year, month = value.year, value.month - 1
    if month == 0:
        year, month = year - 1, 12
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _latest_closed_candle_open(now, interval):
    """Return the open time of the latest candle that has fully closed."""
    now = now.astimezone(timezone.utc)
    if interval == "1M":
        return _previous_month_start(now)
    if interval == "1w":
        monday = (now - timedelta(days=now.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return monday - timedelta(weeks=1)

    interval_seconds = FIXED_INTERVAL_SECONDS.get(interval)
    if interval_seconds is None:
        raise ValueError(f"Unsupported Binance Kline interval: {interval}.")
    current_boundary = int(now.timestamp() // interval_seconds) * interval_seconds
    return datetime.fromtimestamp(
        current_boundary - interval_seconds, tz=timezone.utc
    )


def _to_utc(value, field_name):
    """Normalize a database timestamp to UTC, preserving NULL as None."""
    if value is None:
        return None
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"Database field {field_name} must be a UTC-aware timestamp.")
    return value.astimezone(timezone.utc)


@task
def prepare_historical_execution_context(coverage_start_override=None):
    """Load settings and summarize Silver coverage for every configured pair.

    The task does not find internal gaps. The next task handles that. The
    returned execution ID is reused by retries to identify the Bronze batch.
    """
    symbols = _comma_separated_setting("KLINE_SYMBOLS", "BTCUSDT")
    intervals = _comma_separated_setting("KLINE_INTERVALS", "1m")
    unsupported = sorted(set(intervals) - SUPPORTED_INTERVALS)
    if unsupported:
        raise ValueError("Unsupported Kline intervals: " + ", ".join(unsupported))

    # The test DAG can pass a fixed coverage date without changing the
    # environment used by other historical runs. The mode still comes from
    # the database coverage query below.
    coverage_date = _coverage_start_date(coverage_start_override)
    coverage_start = datetime.combine(
        coverage_date, time.min, tzinfo=timezone.utc
    )
    prepared_at = datetime.now(timezone.utc)
    pairs = [(symbol, interval) for symbol in symbols for interval in intervals]
    sql = read_required_sql("005_get_silver_coverage.sql")
    pair_contexts = []

    database = connect_to_project_database()
    try:
        with database.cursor() as cursor:
            for symbol, interval in pairs:
                target_end = _latest_closed_candle_open(prepared_at, interval)
                if target_end < coverage_start:
                    raise ValueError(
                        f"Coverage start is after the latest eligible {symbol} "
                        f"{interval} candle."
                    )
                cursor.execute(
                    sql,
                    {
                        "symbol": symbol,
                        "interval": interval,
                        "coverage_start": coverage_start,
                        "target_end": target_end,
                    },
                )
                row = cursor.fetchone()
                if row is None or len(row) != 5:
                    raise ValueError(
                        "Coverage SQL must return one row with symbol, interval, "
                        "earliest_open_time, latest_open_time, and candle_count."
                    )
                returned_symbol, returned_interval, earliest, latest, count = row
                if (returned_symbol, returned_interval) != (symbol, interval):
                    raise ValueError("Coverage SQL returned a different symbol/interval.")

                earliest = _to_utc(earliest, "earliest_open_time")
                latest = _to_utc(latest, "latest_open_time")
                if (earliest is None) != (latest is None):
                    raise ValueError("Coverage SQL returned an incomplete time range.")
                if (earliest is None) != (count == 0):
                    raise ValueError("Coverage SQL returned an inconsistent candle count.")
                if count < 0 or (earliest and latest and earliest > latest):
                    raise ValueError("Coverage SQL returned an invalid time range or count.")

                # Realtime rows may already exist. If the first stored candle
                # is later than coverage_start, historical initialization must
                # still fill the beginning of the requested range.
                starts_at_coverage = earliest == coverage_start
                mode = "recovery" if starts_at_coverage else "initialization"
                pair_contexts.append(
                    {
                        "symbol": symbol,
                        "interval": interval,
                        "coverage_start": coverage_start.isoformat(),
                        "target_end": target_end.isoformat(),
                        "earliest_silver_open_time": (
                            earliest.isoformat() if earliest else None
                        ),
                        "latest_silver_open_time": (
                            latest.isoformat() if latest else None
                        ),
                        "silver_candle_count": int(count),
                        "coverage_starts_at_configured_start": starts_at_coverage,
                        "execution_mode": mode,
                    }
                )
    finally:
        database.close()

    modes = {pair["execution_mode"] for pair in pair_contexts}
    execution_mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    context = {
        "execution_id": str(uuid.uuid4()),
        "execution_mode": execution_mode,
        "coverage_start": coverage_start.isoformat(),
        "prepared_at": prepared_at.isoformat(),
        "pairs": pair_contexts,
    }
    logger.info(
        "Prepared historical context for %d pair(s), mode=%s.",
        len(pair_contexts),
        execution_mode,
    )
    return context
