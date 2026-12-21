"""Print recent prediction and anomaly events with model lineage."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone

from ml.anomalies.isolation_forest.data import SQL_DIRECTORY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.days < 1 or args.limit < 1:
        parser.error("--days and --limit must be positive")
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        parser.error("DATABASE_URL must be configured")
    import psycopg

    statement = (SQL_DIRECTORY / "023_select_recent_model_outputs.sql").read_text(encoding="utf-8")
    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    connection = psycopg.connect(database_url)
    try:
        with connection.cursor() as cursor:
            cursor.execute(statement, {"since": since, "limit": args.limit})
            columns = [item.name for item in cursor.description]
            rows = cursor.fetchmany(args.limit)
    finally:
        connection.close()
    print(json.dumps([dict(zip(columns, row)) for row in rows], default=str, sort_keys=True))


if __name__ == "__main__":
    main()

