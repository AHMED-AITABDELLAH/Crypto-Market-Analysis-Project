"""Database helpers for historical Kline Airflow tasks."""

from scripts.realtime_kline_ingestion.database import (
    connect_to_project_database,
    read_sql_file,
)


def read_required_sql(filename):
    """Load an implemented SQL file or fail clearly while it remains a TODO."""
    statement = read_sql_file(filename)
    executable_lines = [
        line for line in statement.splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]
    if not executable_lines:
        raise RuntimeError(
            f"{filename} is still a TODO for the database teammate; "
            "the historical workflow cannot run this task yet."
        )
    return statement
