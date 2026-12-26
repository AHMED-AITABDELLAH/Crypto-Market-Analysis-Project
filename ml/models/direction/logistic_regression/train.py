"""Train/register Logistic Regression for the 15-minute direction task."""

from __future__ import annotations

import argparse
import json
import os

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.common.market_data import load_training_frames
from ml.common.model_registry import registered_version_from_info
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.models.direction.data import build_direction_dataset, select_direction_features, split_direction_dataset
from ml.models.direction.evaluation import classification_metrics
from ml.models.direction.target import CLASS_NAMES, DEADBAND_RETURN, HORIZON_MINUTES

EXPERIMENT_NAME = "crypto-direction-classification"
MODEL_NAME = "direction_logistic_regression"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols, for example BTCUSDT")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")
    symbols = [part.strip().upper() for part in args.symbols.split(",") if part.strip()] if args.symbols else None

    import mlflow

    features, candles = load_training_frames(symbols=symbols)
    dataset = build_direction_dataset(features, candles)
    train, validation, test, train_cutoff, test_cutoff = split_direction_dataset(dataset)
    train_x, validation_x, test_x = (select_direction_features(part) for part in (train, validation, test))
    train_y, validation_y, test_y = (part["target"].to_numpy(dtype=int) for part in (train, validation, test))
    if set(train_y) != set(range(len(CLASS_NAMES))):
        raise ValueError("training split must contain DOWN, SIDEWAYS, and UP examples")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=args.c,
            max_iter=args.max_iter,
            class_weight="balanced",
            random_state=args.random_state,
        ),
    )
    model.fit(train_x, train_y)
    validation_metrics = classification_metrics(validation_y, model.predict_proba(validation_x))
    test_metrics = classification_metrics(test_y, model.predict_proba(test_x))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="direction-logistic-regression-15m"):
        parameters = {
            "model_name": MODEL_NAME,
            "model_family": "logistic_regression",
            "feature_set_version": FEATURE_SET_VERSION,
            "horizon_minutes": HORIZON_MINUTES,
            "deadband_return": DEADBAND_RETURN,
            "c": args.c,
            "max_iter": args.max_iter,
            "class_weight": "balanced",
            "random_state": args.random_state,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "feature_names": json.dumps(MODEL_FEATURES),
        }
        mlflow.log_params(parameters)
        mlflow.log_metrics({f"validation_{name}": value for name, value in validation_metrics.items()})
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        mlflow.set_tags({"task": "direction_classification", "model_family": "logistic_regression", "target": "15m_direction"})
        mlflow.log_dict(
            {
                **parameters,
                "class_names": list(CLASS_NAMES),
                "train_cutoff": train_cutoff.isoformat(),
                "validation_test_cutoff": test_cutoff.isoformat(),
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
            },
            "metadata/direction_logistic_regression_metadata.json",
        )
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="direction_logistic_regression_model",
            registered_model_name=MODEL_NAME,
            input_example=train_x.head(5),
        )
        run_id = mlflow.active_run().info.run_id
        version = registered_version_from_info(mlflow, MODEL_NAME, info)
        print(json.dumps({"model_name": MODEL_NAME, "mlflow_run_id": run_id, "registered_model_version": version, "model_uri": info.model_uri, "validation_metrics": validation_metrics, "test_metrics": test_metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
