"""Train and evaluate the 15-minute volatility XGBoost regressor from Gold."""

from __future__ import annotations

import argparse
import json
import os

from ml.targets.volatility import build_volatility_dataset, chronological_split
from ml.training.volatility_data import load_volatility_training_frames
from ml.training.volatility_regression import train_volatility_regressor
from ml.training.prediction_store import write_market_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols, for example BTCUSDT")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI; defaults to MLFLOW_TRACKING_URI",
    )
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")

    symbols = (
        [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else None
    )
    features, candles = load_volatility_training_frames(symbols=symbols)
    dataset = build_volatility_dataset(features, candles)
    split = chronological_split(dataset)
    result = train_volatility_regressor(
        split,
        tracking_uri=args.tracking_uri,
        prediction_writer=write_market_predictions,
    )
    print(json.dumps(result.__dict__, sort_keys=True))


if __name__ == "__main__":
    main()
