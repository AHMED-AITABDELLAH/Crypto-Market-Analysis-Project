import pandas as pd

from ml.features.feature_engineering import demo_candles
from scripts.feature_generation import generate_features as generation


class FakeCursor:
    def __init__(self):
        self.rows = []
        self.upserts = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, statement, parameters):
        if "WITH previous_candles" in statement:
            source = demo_candles().iloc[:90]
            self.rows = list(source.itertuples(index=False, name=None))
        else:
            self.rows = [
                ("BTCUSDT", "1m", pd.Timestamp("2026-01-01 01:29", tz="UTC"))
            ]

    def fetchall(self):
        return self.rows

    def executemany(self, statement, parameters):
        self.upserts.extend(parameters)


class FakeConnection:
    def __init__(self):
        self.fake_cursor = FakeCursor()
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self.fake_cursor

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_historical_generation_upserts_only_batch_targets(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(generation, "connect_to_project_database", lambda: connection)

    result = generation.generate_historical_features(
        "batch-1",
        {"batch_id": "batch-1", "silver_candle_count": 1, "invalid_candle_count": 0},
    )

    assert result["status"] == "completed"
    assert result["feature_target_count"] == 1
    assert result["feature_ready_count"] == 1
    assert connection.committed and connection.closed
    assert len(connection.fake_cursor.upserts) == 1
    assert connection.fake_cursor.upserts[0]["open_time"] == pd.Timestamp(
        "2026-01-01 01:29", tz="UTC"
    ).to_pydatetime()


def test_realtime_generation_is_idempotent_for_repeated_event_ids(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(generation, "connect_to_project_database", lambda: connection)

    result = generation.generate_realtime_features([17, 17], etl_result=1)

    assert result["status"] == "completed"
    assert result["feature_target_count"] == 1
    assert len(connection.fake_cursor.upserts) == 1
    statement = generation.read_required_sql("016_upsert_market_features.sql")
    assert "ON CONFLICT (symbol, interval, open_time, feature_set_version)" in statement
    assert "OR EXCLUDED.feature_ready = TRUE" in statement


def test_historical_feature_task_fails_on_mismatched_batch():
    try:
        generation.generate_historical_features("batch-1", {"batch_id": "batch-2"})
    except ValueError as error:
        assert "different batches" in str(error)
    else:
        raise AssertionError("Mismatched historical batches must fail.")
