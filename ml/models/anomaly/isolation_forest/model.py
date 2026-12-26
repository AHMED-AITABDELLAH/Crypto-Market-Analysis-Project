"""Train, register, and evaluate an unsupervised Isolation Forest detector."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ml.models.anomaly.rule_based.model import RuleConfig, score_rule_anomalies
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.common.model_registry import mlflow_flavor, registered_version_from_info

MODEL_NAME = "isolation_forest_market_anomaly_detector"
EXPERIMENT_NAME = "crypto-market-anomaly-isolation-forest"
CONTAMINATION_CANDIDATES = (0.01, 0.02)
ESTIMATOR_CANDIDATES = (100, 200)
RANDOM_SEED = 42


@dataclass(frozen=True)
class IsolationForestTrainingResult:
    model_name: str
    mlflow_run_id: str
    registered_model_version: str
    selected_parameters: dict[str, float | int]
    threshold: float
    metrics: dict[str, float]
    test_anomaly_rows: int
    persisted_anomaly_rows: int
    representative_test_events: list[dict]


def _time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    timestamps = pd.DatetimeIndex(frame["open_time"].drop_duplicates().sort_values())
    train_index = int(len(timestamps) * 0.70)
    validation_index = int(len(timestamps) * 0.85)
    if train_index < 1 or validation_index <= train_index or validation_index >= len(timestamps):
        raise ValueError("not enough distinct timestamps for chronological anomaly partitions")
    train_cutoff = timestamps[train_index]
    validation_cutoff = timestamps[validation_index]
    train = frame.loc[frame["open_time"] < train_cutoff].copy()
    validation = frame.loc[
        frame["open_time"].ge(train_cutoff) & frame["open_time"].lt(validation_cutoff)
    ].copy()
    test = frame.loc[frame["open_time"].ge(validation_cutoff)].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("chronological anomaly split has an empty partition")
    return train, validation, test, train_cutoff, validation_cutoff


def _jaccard(left: set[tuple[str, pd.Timestamp]], right: set[tuple[str, pd.Timestamp]]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _key_set(frame: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    return {
        (str(row.symbol), pd.Timestamp(row.open_time))
        for row in frame.itertuples(index=False)
    }


def train_isolation_forest(
    features: pd.DataFrame,
    *,
    tracking_uri: str,
    prediction_writer: Callable[[list[dict]], int] | None = None,
    rule_config: RuleConfig = RuleConfig(),
) -> IsolationForestTrainingResult:
    """Select a detector using validation agreement with rules, then test once.

    The agreement score is only an unsupervised selection proxy; it is not an
    accuracy measure because this project has no verified anomaly labels.
    The selected model is fitted on the training period, while its threshold
    is set from validation scores at the configured contamination rate.
    """
    if not tracking_uri.strip():
        raise ValueError("an MLflow tracking URI is required")
    required = {
        "symbol", "interval", "open_time", "feature_set_version", "feature_ready", *MODEL_FEATURES
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"features missing Isolation Forest columns: {', '.join(sorted(missing))}")
    frame = features.loc[
        features["feature_ready"].eq(True)
        & features["feature_set_version"].eq(FEATURE_SET_VERSION)
    ].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame = frame.sort_values(["open_time", "symbol"], kind="mergesort").reset_index(drop=True)
    matrix = frame.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
    if matrix.empty or not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("ready feature rows must contain finite MODEL_FEATURES")
    frame.loc[:, MODEL_FEATURES] = matrix
    train, validation, test, train_cutoff, validation_cutoff = _time_split(frame)
    train_x = train.loc[:, MODEL_FEATURES]
    validation_x = validation.loc[:, MODEL_FEATURES]
    test_x = test.loc[:, MODEL_FEATURES]
    rule_anomalies = score_rule_anomalies(frame, rule_config)
    validation_rule = rule_anomalies.loc[rule_anomalies["open_time"].isin(validation["open_time"])]
    test_rule = rule_anomalies.loc[rule_anomalies["open_time"].isin(test["open_time"])]

    try:
        import mlflow
        from sklearn.ensemble import IsolationForest
    except ImportError as exc:
        raise RuntimeError("Isolation Forest training requires ml/requirements-training.txt") from exc

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    sample_candidates = tuple(sorted({min(256, len(train_x)), min(512, len(train_x))}))
    candidates = []
    with mlflow.start_run(run_name="isolation-forest-market-anomaly"):
        candidate_index = 0
        validation_rule_keys = _key_set(validation_rule)
        for estimator_count in ESTIMATOR_CANDIDATES:
            for max_samples in sample_candidates:
                model = IsolationForest(
                    n_estimators=estimator_count,
                    max_samples=max_samples,
                    contamination="auto",
                    random_state=RANDOM_SEED,
                    n_jobs=1,
                )
                model.fit(train_x)
                validation_score = -model.score_samples(validation_x)
                for contamination in CONTAMINATION_CANDIDATES:
                    threshold = float(np.quantile(validation_score, 1.0 - contamination))
                    mask = validation_score >= threshold
                    anomaly_keys = _key_set(validation.loc[mask])
                    overlap = _jaccard(anomaly_keys, validation_rule_keys)
                    rate = float(mask.mean())
                    candidates.append({
                        "model": model,
                        "n_estimators": estimator_count,
                        "max_samples": max_samples,
                        "contamination": contamination,
                        "threshold": threshold,
                        "validation_overlap_jaccard": overlap,
                        "validation_anomaly_rate": rate,
                    })
                    mlflow.log_metrics({
                        f"candidate_{candidate_index}_validation_rule_overlap_jaccard": overlap,
                        f"candidate_{candidate_index}_validation_anomaly_rate": rate,
                    })
                    candidate_index += 1
        selected = max(
            candidates,
            key=lambda item: (
                item["validation_overlap_jaccard"],
                -item["n_estimators"],
                -item["max_samples"],
                -item["contamination"],
            ),
        )
        model = selected["model"]
        threshold = float(selected["threshold"])
        model.anomaly_threshold_ = threshold
        model.anomaly_score_convention_ = "higher_is_more_anomalous; score=-score_samples"
        model.anomaly_contamination_ = float(selected["contamination"])

        test_score = -model.score_samples(test_x)
        test_mask = test_score >= threshold
        test_rule_keys = _key_set(test_rule)
        test_if_keys = _key_set(test.loc[test_mask])
        overlap = _jaccard(test_if_keys, test_rule_keys)
        intersection = len(test_if_keys & test_rule_keys)
        precision_vs_rules = intersection / len(test_if_keys) if test_if_keys else 0.0
        recall_vs_rules = intersection / len(test_rule_keys) if test_rule_keys else 0.0
        scored_test = test[["symbol", "open_time"]].copy()
        scored_test["isolation_forest_score"] = test_score
        ranked_overlap = scored_test.merge(
            test_rule[["symbol", "open_time", "anomaly_score"]].rename(
                columns={"anomaly_score": "rule_score"}
            ),
            on=["symbol", "open_time"],
            how="inner",
        )
        rank_correlation = (
            float(ranked_overlap["isolation_forest_score"].corr(ranked_overlap["rule_score"], method="spearman"))
            if len(ranked_overlap) > 1
            else 0.0
        )
        if not np.isfinite(rank_correlation):
            rank_correlation = 0.0
        metrics = {
            "validation_rule_overlap_jaccard": float(selected["validation_overlap_jaccard"]),
            "validation_anomaly_rate": float(selected["validation_anomaly_rate"]),
            "test_isolation_forest_anomaly_rate": float(test_mask.mean()),
            "test_rule_anomaly_rate": float(len(test_rule) / len(test)),
            "test_rule_isolation_overlap_jaccard": overlap,
            "test_if_event_share_also_flagged_by_rules": precision_vs_rules,
            "test_rule_event_share_flagged_by_if": recall_vs_rules,
            "test_score_spearman_on_rule_events": rank_correlation,
            "test_score_mean": float(np.mean(test_score)),
            "test_score_p95": float(np.quantile(test_score, 0.95)),
        }
        parameters = {
            "model_name": MODEL_NAME,
            "feature_set_version": FEATURE_SET_VERSION,
            "feature_names": json.dumps(MODEL_FEATURES),
            "random_seed": RANDOM_SEED,
            "training_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "training_start": train["open_time"].min().isoformat(),
            "training_end": train["open_time"].max().isoformat(),
            "validation_start": validation["open_time"].min().isoformat(),
            "validation_end": validation["open_time"].max().isoformat(),
            "test_start": test["open_time"].min().isoformat(),
            "test_end": test["open_time"].max().isoformat(),
            "selection_proxy": "validation Jaccard overlap with rule-based detector; no ground truth labels",
            "selected_n_estimators": int(selected["n_estimators"]),
            "selected_max_samples": int(selected["max_samples"]),
            "selected_contamination": float(selected["contamination"]),
            "validation_threshold": threshold,
            "score_convention": "higher_is_more_anomalous; score=-score_samples",
        }
        mlflow.log_params(parameters)
        mlflow.set_tags({
            "task": "unsupervised_anomaly_detection",
            "model_name": MODEL_NAME,
            "feature_set_version": FEATURE_SET_VERSION,
            "selection_proxy": "validation_rule_overlap_no_ground_truth",
        })
        mlflow.log_metrics(metrics)
        metadata = {**parameters, "comparison_metrics": metrics}
        with tempfile.TemporaryDirectory(prefix="isolation_forest_") as temporary_directory:
            metadata_path = Path(temporary_directory) / "isolation_forest_metadata.json"
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        model_info = mlflow_flavor(mlflow, "sklearn").log_model(
            sk_model=model,
            name="registered_model",
            registered_model_name=MODEL_NAME,
            input_example=train_x.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        registered_version = registered_version_from_info(mlflow, MODEL_NAME, model_info)
        run_id = mlflow.active_run().info.run_id

    anomalous_rows = test.loc[test_mask].copy()
    anomalous_rows["anomaly_score"] = test_score[test_mask]
    top_test_rows = test.assign(anomaly_score=test_score).nlargest(10, "anomaly_score")
    rule_reason_by_key = {
        (str(row.symbol), pd.Timestamp(row.open_time)): row.reason
        for row in test_rule.itertuples(index=False)
    }
    representative_events = [
        {
            "symbol": str(row.symbol),
            "open_time": row.open_time.isoformat(),
            "isolation_forest_score": float(row.anomaly_score),
            "isolation_forest_flagged": bool(row.anomaly_score >= threshold),
            "rule_reason": rule_reason_by_key.get((str(row.symbol), pd.Timestamp(row.open_time))),
        }
        for row in top_test_rows.itertuples(index=False)
    ]
    records = [
        {
            "symbol": row.symbol,
            "interval": row.interval,
            "open_time": row.open_time.to_pydatetime(),
            "feature_set_version": row.feature_set_version,
            "model_name": MODEL_NAME,
            "model_version": registered_version,
            "anomaly_score": float(row.anomaly_score),
            "reason": f"isolation_forest_score={row.anomaly_score:.8g};threshold={threshold:.8g}",
            "scoring_context": "historical_test",
            "mlflow_run_id": run_id,
        }
        for row in anomalous_rows.itertuples(index=False)
    ]
    persisted = prediction_writer(records) if prediction_writer else 0
    return IsolationForestTrainingResult(
        model_name=MODEL_NAME,
        mlflow_run_id=run_id,
        registered_model_version=registered_version,
        selected_parameters={
            "n_estimators": int(selected["n_estimators"]),
            "max_samples": int(selected["max_samples"]),
            "contamination": float(selected["contamination"]),
        },
        threshold=threshold,
        metrics=metrics,
        test_anomaly_rows=len(records),
        persisted_anomaly_rows=persisted,
        representative_test_events=representative_events,
    )
