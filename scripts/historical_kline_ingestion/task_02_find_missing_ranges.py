"""Ask the database for compact ranges of missing closed Silver candles."""

from datetime import datetime, timezone

from airflow.sdk import task

from services.database.connection import connect_to_project_database, read_required_sql


def _parse_utc(value, field_name):
    """Parse an ISO timestamp from a preceding Airflow task's XCom result."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone.")
    return parsed.astimezone(timezone.utc)


@task
def find_missing_ranges(execution_context):
    """Return contiguous missing time ranges without listing every minute.

    The SQL query returns one row per missing range, with inclusive
    missing_start and missing_end timestamps. It checks Silver only; Bronze
    records that have not reached Silver remain eligible for refetch/retry.
    """
    sql = read_required_sql("006_find_missing_kline_ranges.sql")
    missing_ranges = []
    database = connect_to_project_database()
    try:
        with database.cursor() as cursor:
            for pair in execution_context["pairs"]:
                cursor.execute(
                    sql,
                    {
                        "symbol": pair["symbol"],
                        "interval": pair["interval"],
                        "coverage_start": _parse_utc(
                            pair["coverage_start"], "coverage_start"
                        ),
                        "target_end": _parse_utc(pair["target_end"], "target_end"),
                    },
                )
                for row in cursor.fetchall():
                    if len(row) != 4:
                        raise ValueError(
                            "Gap SQL must return symbol, interval, missing_start, "
                            "and missing_end."
                        )
                    symbol, interval, start, end = row
                    if (symbol, interval) != (pair["symbol"], pair["interval"]):
                        raise ValueError("Gap SQL returned an unrequested pair.")
                    if start.tzinfo is None or end.tzinfo is None:
                        raise ValueError("Gap SQL timestamps must include a timezone.")
                    start = start.astimezone(timezone.utc)
                    end = end.astimezone(timezone.utc)
                    if start > end:
                        raise ValueError("Gap SQL returned a reversed time range.")
                    coverage_start = _parse_utc(
                        pair["coverage_start"], "coverage_start"
                    )
                    target_end = _parse_utc(pair["target_end"], "target_end")
                    if start < coverage_start or end > target_end:
                        raise ValueError("Gap SQL returned a range outside requested coverage.")
                    missing_ranges.append(
                        {
                            "symbol": symbol,
                            "interval": interval,
                            "missing_start": start.isoformat(),
                            "missing_end": end.isoformat(),
                        }
                    )
    finally:
        database.close()

    return {
        "execution_id": execution_context["execution_id"],
        "execution_mode": execution_context["execution_mode"],
        "missing_range_count": len(missing_ranges),
        "missing_ranges": missing_ranges,
    }
