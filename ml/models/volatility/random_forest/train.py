"""Train and evaluate the Random Forest 15-minute volatility candidate from Gold."""

from __future__ import annotations

import argparse
import json
import os

from ml.common.market_data import load_training_frames
from ml.models.volatility.target import build_volatility_dataset, chronological_split
from ml.models.volatility.random_forest.model import (
    RandomForestConfig,
    train_random_forest_volatility,
)


def _parse_max_features(value: str) -> float | str:
    if value in {"sqrt", "log2"}:
        return value
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "max-features must be a fraction in (0, 1], 'sqrt', or 'log2'"
        ) from exc
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("a numeric max-features value must be in (0, 1]")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols, for example BTCUSDT")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="MLflow tracking URI; defaults to MLFLOW_TRACKING_URI",
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--min-samples-split", type=int, default=10)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--max-features", type=_parse_max_features, default=0.8)
    parser.add_argument("--max-samples", type=float, default=0.8)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")

    symbols = (
        [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
        if args.symbols
        else None
    )
    config = RandomForestConfig(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        max_samples=args.max_samples,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    features, candles = load_training_frames(symbols=symbols)
    dataset = build_volatility_dataset(features, candles)
    split = chronological_split(dataset)
    result = train_random_forest_volatility(
        split,
        tracking_uri=args.tracking_uri,
        config=config,
    )
    print(json.dumps(result.__dict__, sort_keys=True))


if __name__ == "__main__":
    main()
