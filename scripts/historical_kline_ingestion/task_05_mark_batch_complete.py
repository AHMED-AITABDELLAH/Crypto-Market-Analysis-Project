"""Mark a historical batch complete after its Silver upsert succeeds."""

from datetime import datetime, timezone

from airflow.sdk import task

from .database import connect_to_project_database, read_required_sql


@task
def mark_batch_complete(etl_result):
    """Persist successful batch status; retries remain safe through batch ID."""
    batch_id = etl_result.get("batch_id")
    if not batch_id:
        return {"batch_id": None, "status": "no_work"}

    sql = read_required_sql("011_mark_historical_batch_complete.sql")
    database = connect_to_project_database()
    try:
        with database.cursor() as cursor:
            cursor.execute(
                sql,
                {
                    "batch_id": batch_id,
                    "completed_at": datetime.now(timezone.utc),
                    "silver_candle_count": etl_result["silver_candle_count"],
                },
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"Batch status SQL did not update exactly one batch: {batch_id}."
                )
        database.commit()
    except Exception:
        database.rollback()
        raise
    finally:
        database.close()

    return {"batch_id": batch_id, "status": "completed"}
