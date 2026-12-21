"""Replay bounded historical ready features through the live anomaly scorer."""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta

import pandas as pd

from ml.anomalies.isolation_forest.data import load_ready_anomaly_features
from ml.anomalies.isolation_forest.rules import RuleConfig
from ml.anomalies.isolation_forest.realtime_scoring import score_anomaly_keys


def _utc(value: str) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive UTC timestamp")
    parser.add_argument("--end", required=True, help="Inclusive UTC timestamp")
    args = parser.parse_args()
    start, end = _utc(args.start), _utc(args.end)
    if end < start:
        parser.error("--end must not be earlier than --start")
    lookback = int(os.getenv("ANOMALY_RULE_LOOKBACK_CANDLES", "60"))
    features = load_ready_anomaly_features(
        symbol=args.symbol,
        start_time=(start - timedelta(minutes=lookback)).to_pydatetime(),
        end_time=end.to_pydatetime(),
    )
    selected = features.loc[features["open_time"].between(start, end)]
    keys = [
        {"symbol": row.symbol, "interval": row.interval, "open_time": row.open_time.isoformat()}
        for row in selected.itertuples(index=False)
    ]
    result = score_anomaly_keys(keys, scoring_context="historical_replay", config=RuleConfig(
        lookback_candles=lookback,
        min_history_candles=int(os.getenv("ANOMALY_RULE_MIN_HISTORY_CANDLES", "20")),
        high_volume_ratio=float(os.getenv("ANOMALY_RULE_HIGH_VOLUME_RATIO", "3.0")),
        low_volume_ratio=float(os.getenv("ANOMALY_RULE_LOW_VOLUME_RATIO", "0.25")),
        price_move_z_threshold=float(os.getenv("ANOMALY_RULE_PRICE_MOVE_Z", "4.0")),
        minimum_price_move=float(os.getenv("ANOMALY_RULE_MIN_PRICE_MOVE", "0.001")),
        model_version=os.getenv("ANOMALY_RULES_VERSION", "v1"),
    ))
    print(json.dumps({"symbol": args.symbol.upper(), "start": start.isoformat(), "end": end.isoformat(), **result}, sort_keys=True))


if __name__ == "__main__":
    main()

