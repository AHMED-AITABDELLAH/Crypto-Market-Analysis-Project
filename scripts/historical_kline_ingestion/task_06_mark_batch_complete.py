"""Mark a historical batch complete after its Silver upsert succeeds."""

from datetime import datetime, timedelta, timezone

import psycopg
from airflow.sdk import task
from airflow.sdk.exceptions import AirflowFailException

from services.database.connection import connect_to_project_database, read_required_sql


# Retry transient database failures so a committed ETL batch is not left
# pending just because its completion update briefly failed.
@task(retries=3, retry_delay=timedelta(seconds=30))
def mark_batch_complete(etl_result):
    """Persist successful batch status; retries remain safe through batch ID."""
    batch_id = etl_result.get("batch_id")
    if not batch_id:
        return {"batch_id": None, "status": "no_work"}

    database = None
    try:
        sql = read_required_sql("011_mark_historical_batch_complete.sql")
        database = connect_to_project_database()
        with database.cursor() as cursor:
            cursor.execute(
                sql,
                {
                    "batch_id": batch_id,
                    "completed_at": datetime.now(timezone.utc),
                    "silver_candle_count": etl_result["silver_candle_count"],
                    "invalid_candle_count": etl_result["invalid_candle_count"],
                },
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"Batch status SQL did not update exactly one batch: {batch_id}."
                )
        database.commit()
    except psycopg.Error:
        if database is not None:
            database.rollback()
        raise
    except Exception as error:
        if database is not None:
            database.rollback()
        raise AirflowFailException(
            f"Historical batch completion failed without retrying: {error}"
        ) from error
    finally:
        if database is not None:
            database.close()

    return {"batch_id": batch_id, "status": "completed"}
