"""Run leakage-safe multi-window volatility and anomaly robustness reports."""

from __future__ import annotations

import argparse
import json
import os

from ml.anomalies.isolation_forest.rules import RuleConfig
from ml.training.rolling_evaluation import run_rolling_robustness
from ml.training.volatility_data import load_volatility_training_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--test-windows", type=int, default=3)
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")
    symbols = (
        [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else None
    )
    features, candles = load_volatility_training_frames(symbols=symbols)
    rule_config = RuleConfig(
        lookback_candles=int(os.getenv("ANOMALY_RULE_LOOKBACK_CANDLES", "60")),
        min_history_candles=int(os.getenv("ANOMALY_RULE_MIN_HISTORY_CANDLES", "20")),
        high_volume_ratio=float(os.getenv("ANOMALY_RULE_HIGH_VOLUME_RATIO", "3.0")),
        low_volume_ratio=float(os.getenv("ANOMALY_RULE_LOW_VOLUME_RATIO", "0.25")),
        price_move_z_threshold=float(os.getenv("ANOMALY_RULE_PRICE_MOVE_Z", "4.0")),
        minimum_price_move=float(os.getenv("ANOMALY_RULE_MIN_PRICE_MOVE", "0.001")),
        model_version=os.getenv("ANOMALY_RULES_VERSION", "v1"),
    )
    result = run_rolling_robustness(
        features,
        candles,
        tracking_uri=args.tracking_uri,
        rule_config=rule_config,
        test_window_count=args.test_windows,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()


