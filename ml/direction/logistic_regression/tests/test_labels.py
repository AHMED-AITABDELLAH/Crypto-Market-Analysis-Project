"""Small unit tests for the Logistic Regression candidate package."""
import pandas as pd
from ml.targets.direction_target import make_labels

def test_direction_label_requires_exact_future_candle():
    rows = pd.DataFrame({
        "symbol": ["BTCUSDT", "BTCUSDT", "BTCUSDT"],
        "interval": ["1m", "1m", "1m"],
        "open_time": pd.to_datetime([
            "2026-01-01T00:00:00Z", "2026-01-01T00:14:00Z", "2026-01-01T00:15:00Z"
        ]),
        "close_price": [100.0, 101.0, 102.0],
    })
    labels = make_labels(rows)
    assert labels.iloc[0] == "UP"
    assert pd.isna(labels.iloc[1])
