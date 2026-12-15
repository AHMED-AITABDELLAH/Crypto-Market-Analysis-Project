"""Database helpers for historical Kline Airflow tasks."""

from scripts.realtime_kline_ingestion.database import (
    connect_to_project_database,
    read_sql_file,
)


def read_required_sql(filename):
    """Load an implemented SQL file and reject files containing comments only."""
    statement = read_sql_file(filename)
    executable_lines = [
        line for line in statement.splitlines()
        if line.strip() and not line.lstrip().startswith("--")
    ]
    if not executable_lines:
        raise RuntimeError(
            f"{filename} contains comments only; add an executable SQL statement "
            "before running this task."
        )
    return statement
