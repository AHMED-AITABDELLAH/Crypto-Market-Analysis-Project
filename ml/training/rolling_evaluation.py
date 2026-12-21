"""Leakage-safe multi-window robustness evaluation for volatility and anomalies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.anomalies.isolation_forest.rules import RuleConfig, score_rule_anomalies
from ml.config import TRAIN_RATIO, VAL_RATIO
from ml.evaluation.volatility_evaluation import regression_metrics
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.targets.volatility import (
    TARGET_COLUMN as VOLATILITY_TARGET_COLUMN,
    build_volatility_dataset,
    chronological_split,
    select_model_features,
)
from ml.volatility.xgboost.trainer import (
    BOOSTER_PARAMETERS,
    EARLY_STOPPING_ROUNDS,
    NUM_BOOST_ROUNDS,
)


def _test_windows(frame: pd.DataFrame, count: int = 3) -> list[tuple[str, pd.DataFrame]]:
    timestamps = pd.DatetimeIndex(frame["open_time"].drop_duplicates().sort_values())
    if len(timestamps) < count:
        raise ValueError(f"test partition needs at least {count} distinct timestamps")
    edges = np.linspace(0, len(timestamps), count + 1, dtype=int)
    windows = []
    for index in range(count):
        start = timestamps[edges[index]]
        end = timestamps[edges[index + 1]] if index + 1 < count else None
        rows = frame.loc[frame["open_time"].ge(start)]
        if end is not None:
            rows = rows.loc[rows["open_time"].lt(end)]
        windows.append((f"window_{index + 1}", rows.copy()))
    return windows


def _fit_volatility_xgb(
    xgb: Any,
    train_x,
    train_y,
    validation_x,
    validation_y,
):
    dtrain = xgb.DMatrix(train_x, label=train_y, feature_names=MODEL_FEATURES)
    dvalidation = xgb.DMatrix(validation_x, label=validation_y, feature_names=MODEL_FEATURES)
    return xgb.train(
        params=BOOSTER_PARAMETERS,
        dtrain=dtrain,
        num_boost_round=NUM_BOOST_ROUNDS,
        evals=[(dvalidation, "validation")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )


def run_rolling_robustness(
    feature_rows: pd.DataFrame,
    silver_candles: pd.DataFrame,
    *,
    tracking_uri: str,
    rule_config: RuleConfig = RuleConfig(),
    test_window_count: int = 3,
) -> dict:
    """Evaluate the volatility model and anomaly detectors on chronological windows.

    Validation selects volatility boosting rounds and the Isolation Forest
    threshold. Held-out windows are evaluated once, without prediction-model
    training or tuning on those windows.
    """
    if not tracking_uri.strip():
        raise ValueError("an MLflow tracking URI is required")
    try:
        import mlflow
        import xgboost as xgb
        from sklearn.ensemble import IsolationForest
    except ImportError as exc:
        raise RuntimeError("Rolling robustness requires training dependencies") from exc

    volatility = build_volatility_dataset(feature_rows, silver_candles)
    volatility_split = chronological_split(volatility)
    vol_windows = _test_windows(volatility_split.test, test_window_count)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("crypto-rolling-robustness")
    result: dict[str, Any] = {"volatility": {}, "anomalies": {}}
    logged_metrics: dict[str, float] = {}

    with mlflow.start_run(run_name="volatility-anomaly-robustness"):
        vol_train_x = select_model_features(volatility_split.train)
        vol_validation_x = select_model_features(volatility_split.validation)
        vol_train_y = volatility_split.train[VOLATILITY_TARGET_COLUMN].to_numpy(dtype=float)
        vol_validation_y = volatility_split.validation[VOLATILITY_TARGET_COLUMN].to_numpy(dtype=float)
        vol_model = _fit_volatility_xgb(
            xgb,
            vol_train_x,
            vol_train_y,
            vol_validation_x,
            vol_validation_y,
        )
        vol_best = int(getattr(vol_model, "best_iteration", NUM_BOOST_ROUNDS - 1))
        for name, window in vol_windows:
            matrix = xgb.DMatrix(select_model_features(window), feature_names=MODEL_FEATURES)
            predicted = np.maximum(0, vol_model.predict(matrix, iteration_range=(0, vol_best + 1)))
            actual = window[VOLATILITY_TARGET_COLUMN].to_numpy(dtype=float)
            model_metrics = regression_metrics(actual, predicted)
            baseline_metrics = regression_metrics(
                actual, window["realized_vol_15m"].to_numpy(dtype=float)
            )
            result["volatility"][name] = {
                "start": window["open_time"].min().isoformat(),
                "end": window["open_time"].max().isoformat(),
                "rows": len(window),
                "xgboost": model_metrics,
                "persistence": baseline_metrics,
            }
            logged_metrics.update({f"vol_{name}_xgb_{key}": value for key, value in model_metrics.items()})
            logged_metrics.update({f"vol_{name}_persistence_{key}": value for key, value in baseline_metrics.items()})

        ready = feature_rows.loc[
            feature_rows["feature_ready"].eq(True)
            & feature_rows["feature_set_version"].eq(FEATURE_SET_VERSION)
        ].copy()
        ready["open_time"] = pd.to_datetime(ready["open_time"], utc=True)
        ready = ready.sort_values(["open_time", "symbol"], kind="mergesort").reset_index(drop=True)
        times = pd.DatetimeIndex(ready["open_time"].drop_duplicates().sort_values())
        if len(times) < 3:
            raise ValueError("not enough ready feature timestamps for anomaly partitions")
        train_cutoff = times[int(len(times) * TRAIN_RATIO)]
        validation_cutoff = times[int(len(times) * (TRAIN_RATIO + VAL_RATIO))]
        anomaly_train = ready.loc[ready["open_time"] < train_cutoff]
        anomaly_validation = ready.loc[
            ready["open_time"].ge(train_cutoff) & ready["open_time"].lt(validation_cutoff)
        ]
        anomaly_test = ready.loc[ready["open_time"].ge(validation_cutoff)]
        anomaly_train_x = anomaly_train.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        anomaly_validation_x = anomaly_validation.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        anomaly_test_x = anomaly_test.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        if not all(
            np.isfinite(matrix.to_numpy(dtype=float)).all()
            for matrix in (anomaly_train_x, anomaly_validation_x, anomaly_test_x)
        ):
            raise ValueError("ready anomaly features must be finite")
        isolation = IsolationForest(
            n_estimators=200,
            max_samples=min(256, len(anomaly_train_x)),
            contamination="auto",
            random_state=42,
            n_jobs=1,
        ).fit(anomaly_train_x)
        validation_scores = -isolation.score_samples(anomaly_validation_x)
        anomaly_threshold = float(np.quantile(validation_scores, 0.99))
        rule_events = score_rule_anomalies(ready, rule_config)
        anomaly_windows = _test_windows(anomaly_test, test_window_count)
        for name, window in anomaly_windows:
            window_x = window.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
            scores = -isolation.score_samples(window_x)
            flagged = scores >= anomaly_threshold
            forest_keys = set(zip(window.loc[flagged, "symbol"], window.loc[flagged, "open_time"]))
            rules = rule_events.loc[rule_events["open_time"].isin(window["open_time"])]
            rule_keys = set(zip(rules["symbol"], rules["open_time"]))
            union = forest_keys | rule_keys
            intersection = forest_keys & rule_keys
            jaccard = len(intersection) / len(union) if union else 0.0
            drift = (
                (window_x.mean() - anomaly_train_x.mean()).abs()
                / anomaly_train_x.std(ddof=1).replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).dropna()
            result["anomalies"][name] = {
                "start": window["open_time"].min().isoformat(),
                "end": window["open_time"].max().isoformat(),
                "rows": len(window),
                "isolation_forest_anomaly_rate": float(flagged.mean()),
                "rule_anomaly_rate": float(len(rules) / len(window)),
                "rule_if_overlap_jaccard": jaccard,
                "mean_score": float(np.mean(scores)),
                "p95_score": float(np.quantile(scores, 0.95)),
                "mean_abs_feature_drift_in_train_std": float(drift.mean()) if len(drift) else 0.0,
            }
            logged_metrics.update({
                f"anomaly_{name}_{key}": value
                for key, value in result["anomalies"][name].items()
                if isinstance(value, (int, float))
            })

        mlflow.log_params({
            "feature_set_version": FEATURE_SET_VERSION,
            "feature_names": json_dumps(MODEL_FEATURES),
            "test_window_count": test_window_count,
            "anomaly_validation_threshold_quantile": 0.99,
            "anomaly_score_convention": "higher_is_more_anomalous; score=-score_samples",
            "xgboost_version": xgb.__version__,
            "mlflow_version": mlflow.__version__,
        })
        mlflow.set_tags({
            "task": "volatility_anomaly_robustness_evaluation",
            "test_windows_only": "true",
            "anomaly_metrics_are_ground_truth_accuracy": "false",
        })
        mlflow.log_metrics(logged_metrics)

    return result


def json_dumps(value) -> str:
    import json

    return json.dumps(value, separators=(",", ":"))


