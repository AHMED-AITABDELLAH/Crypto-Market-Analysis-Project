"""Train/register Isolation Forest and compare it with historical rules."""

from __future__ import annotations

import argparse
import json
import os

from ml.models.anomaly.data import load_ready_anomaly_features
from ml.models.anomaly.isolation_forest.model import train_isolation_forest
from ml.models.anomaly.rule_based.model import RuleConfig
from ml.models.anomaly.store import write_market_anomalies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")
    features = load_ready_anomaly_features(symbol=args.symbol)
    config = RuleConfig(
        lookback_candles=int(os.getenv("ANOMALY_RULE_LOOKBACK_CANDLES", "60")),
        min_history_candles=int(os.getenv("ANOMALY_RULE_MIN_HISTORY_CANDLES", "20")),
        high_volume_ratio=float(os.getenv("ANOMALY_RULE_HIGH_VOLUME_RATIO", "3.0")),
        low_volume_ratio=float(os.getenv("ANOMALY_RULE_LOW_VOLUME_RATIO", "0.25")),
        price_move_z_threshold=float(os.getenv("ANOMALY_RULE_PRICE_MOVE_Z", "4.0")),
        minimum_price_move=float(os.getenv("ANOMALY_RULE_MIN_PRICE_MOVE", "0.001")),
        model_version=os.getenv("ANOMALY_RULES_VERSION", "v1"),
    )
    result = train_isolation_forest(
        features,
        tracking_uri=args.tracking_uri,
        prediction_writer=write_market_anomalies,
        rule_config=config,
    )
    print(json.dumps(result.__dict__, sort_keys=True))


if __name__ == "__main__":
    main()
