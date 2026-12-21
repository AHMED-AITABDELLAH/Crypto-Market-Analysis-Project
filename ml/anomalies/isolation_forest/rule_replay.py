"""Detect historical volume/price anomalies and upsert them into Gold."""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta

import pandas as pd

from ml.anomalies.isolation_forest.data import load_ready_anomaly_features
from ml.anomalies.isolation_forest.rules import RULE_MODEL_NAME, RuleConfig, score_rule_anomalies
from ml.anomalies.isolation_forest.store import write_market_anomalies


def _config() -> RuleConfig:
    return RuleConfig(
        lookback_candles=int(os.getenv("ANOMALY_RULE_LOOKBACK_CANDLES", "60")),
        min_history_candles=int(os.getenv("ANOMALY_RULE_MIN_HISTORY_CANDLES", "20")),
        high_volume_ratio=float(os.getenv("ANOMALY_RULE_HIGH_VOLUME_RATIO", "3.0")),
        low_volume_ratio=float(os.getenv("ANOMALY_RULE_LOW_VOLUME_RATIO", "0.25")),
        price_move_z_threshold=float(os.getenv("ANOMALY_RULE_PRICE_MOVE_Z", "4.0")),
        minimum_price_move=float(os.getenv("ANOMALY_RULE_MIN_PRICE_MOVE", "0.001")),
        model_version=os.getenv("ANOMALY_RULES_VERSION", "v1"),
    )


def records_from_anomalies(anomalies: pd.DataFrame, *, context: str) -> list[dict]:
    return [
        {
            "symbol": row.symbol,
            "interval": row.interval,
            "open_time": row.open_time.to_pydatetime(),
            "feature_set_version": row.feature_set_version,
            "model_name": RULE_MODEL_NAME,
            "model_version": row.model_version,
            "anomaly_score": float(row.anomaly_score),
            "reason": row.reason,
            "scoring_context": context,
            "mlflow_run_id": None,
        }
        for row in anomalies.itertuples(index=False)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", required=True, help="Inclusive UTC timestamp")
    parser.add_argument("--end", required=True, help="Inclusive UTC timestamp")
    args = parser.parse_args()
    start = pd.Timestamp(args.start, tz="UTC") if pd.Timestamp(args.start).tzinfo is None else pd.Timestamp(args.start).tz_convert("UTC")
    end = pd.Timestamp(args.end, tz="UTC") if pd.Timestamp(args.end).tzinfo is None else pd.Timestamp(args.end).tz_convert("UTC")
    if end < start:
        parser.error("--end must not be earlier than --start")
    config = _config()
    warmup_start = start - timedelta(minutes=config.lookback_candles)
    features = load_ready_anomaly_features(
        symbol=args.symbol,
        start_time=warmup_start.to_pydatetime(),
        end_time=end.to_pydatetime(),
    )
    anomalies = score_rule_anomalies(features, config)
    anomalies = anomalies.loc[anomalies["open_time"].between(start, end)].copy()
    records = records_from_anomalies(anomalies, context="historical_replay")
    print(json.dumps({
        "symbol": args.symbol.upper(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "feature_rows": len(features),
        "anomaly_rows": len(records),
        "persisted_rows": write_market_anomalies(records),
        "rule_model_name": RULE_MODEL_NAME,
        "rule_model_version": config.model_version,
    }, sort_keys=True))


if __name__ == "__main__":
    main()

