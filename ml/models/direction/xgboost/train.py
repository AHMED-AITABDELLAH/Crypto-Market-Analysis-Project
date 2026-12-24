"""Train/register XGBoost for the 15-minute three-class direction task."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from ml.common.market_data import load_training_frames
from ml.common.model_registry import mlflow_flavor, registered_version_from_info
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.models.direction.data import build_direction_dataset, select_direction_features, split_direction_dataset
from ml.models.direction.evaluation import classification_metrics
from ml.models.direction.target import CLASS_NAMES, DEADBAND_RETURN, HORIZON_MINUTES

EXPERIMENT_NAME = "crypto-direction-classification"
MODEL_NAME = "direction_xgboost_classifier"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols, for example BTCUSDT")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")
    symbols = [part.strip().upper() for part in args.symbols.split(",") if part.strip()] if args.symbols else None

    import mlflow
    import xgboost as xgb

    features, candles = load_training_frames(symbols=symbols)
    dataset = build_direction_dataset(features, candles)
    train, validation, test, train_cutoff, test_cutoff = split_direction_dataset(dataset)
    train_x, validation_x, test_x = (select_direction_features(part) for part in (train, validation, test))
    train_y, validation_y, test_y = (part["target"].to_numpy(dtype=int) for part in (train, validation, test))
    if set(train_y) != set(range(len(CLASS_NAMES))):
        raise ValueError("training split must contain DOWN, SIDEWAYS, and UP examples")

    dtrain = xgb.DMatrix(train_x, label=train_y, feature_names=MODEL_FEATURES)
    dvalidation = xgb.DMatrix(validation_x, label=validation_y, feature_names=MODEL_FEATURES)
    dtest = xgb.DMatrix(test_x, label=test_y, feature_names=MODEL_FEATURES)
    booster_parameters = {
        "objective": "multi:softprob",
        "num_class": len(CLASS_NAMES),
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "max_depth": args.max_depth,
        "eta": args.learning_rate,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "seed": args.random_state,
        "nthread": args.n_jobs,
    }
    booster = xgb.train(
        params=booster_parameters,
        dtrain=dtrain,
        num_boost_round=args.n_estimators,
        evals=[(dvalidation, "validation")],
        early_stopping_rounds=args.early_stopping_rounds,
        verbose_eval=False,
    )
    best_iteration = int(getattr(booster, "best_iteration", args.n_estimators - 1))
    iteration_range = (0, best_iteration + 1)
    validation_probabilities = np.asarray(booster.predict(dvalidation, iteration_range=iteration_range)).reshape(-1, len(CLASS_NAMES))
    test_probabilities = np.asarray(booster.predict(dtest, iteration_range=iteration_range)).reshape(-1, len(CLASS_NAMES))
    validation_metrics = classification_metrics(validation_y, validation_probabilities)
    test_metrics = classification_metrics(test_y, test_probabilities)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="direction-xgboost-15m"):
        parameters = {
            "model_name": MODEL_NAME,
            "model_family": "xgboost",
            "feature_set_version": FEATURE_SET_VERSION,
            "horizon_minutes": HORIZON_MINUTES,
            "deadband_return": DEADBAND_RETURN,
            "num_boost_round": args.n_estimators,
            "early_stopping_rounds": args.early_stopping_rounds,
            "best_iteration": best_iteration,
            "booster_parameters": json.dumps(booster_parameters, sort_keys=True),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "feature_names": json.dumps(MODEL_FEATURES),
        }
        mlflow.log_params(parameters)
        mlflow.log_metrics({f"validation_{name}": value for name, value in validation_metrics.items()})
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})
        mlflow.set_tags({"task": "direction_classification", "model_family": "xgboost", "target": "15m_direction"})
        mlflow.log_dict(
            {
                **parameters,
                "class_names": list(CLASS_NAMES),
                "train_cutoff": train_cutoff.isoformat(),
                "validation_test_cutoff": test_cutoff.isoformat(),
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
            },
            "metadata/direction_xgboost_metadata.json",
        )
        info = mlflow_flavor(mlflow, "xgboost").log_model(
            xgb_model=booster,
            name="direction_xgboost_model",
            registered_model_name=MODEL_NAME,
            input_example=train_x.head(5),
        )
        run_id = mlflow.active_run().info.run_id
        version = registered_version_from_info(mlflow, MODEL_NAME, info)
        print(json.dumps({"model_name": MODEL_NAME, "mlflow_run_id": run_id, "registered_model_version": version, "model_uri": info.model_uri, "validation_metrics": validation_metrics, "test_metrics": test_metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
