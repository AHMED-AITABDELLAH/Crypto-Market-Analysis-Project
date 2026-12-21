"""Live scoring adapters for the four output branches in the realtime DAG."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from psycopg.rows import dict_row

from ml.config import DIRECTION_CLASSES
from ml.features.feature_engineering import FEATURE_SET_VERSION, MODEL_FEATURES
from ml.training.regime_data import REGIME_FEATURES, build_regime_features
from services.database.connection import (
    connect_to_project_database,
    read_required_sql,
)

logger = logging.getLogger(__name__)
MODEL_NAME_BY_TARGET = {
    "price_direction": "price_direction_classifier",
    "volatility": "xgboost_volatility_regressor",
    "market_regime": "market_regime_classifier",
    "anomaly": "isolation_forest_market_anomaly_detector",
}


def _model_uri(target: str) -> str:
    """Use an explicitly configured MLflow champion URI when available."""
    env_name = f"{target.upper()}_MODEL_URI"
    return os.getenv(env_name, f"models:/{MODEL_NAME_BY_TARGET[target]}@champion")


def select_live_feature_rows(raw_event_ids: list[int], feature_generation_result) -> dict:
    """Select ready Gold rows for this run and a bounded history for rolling scorers."""
    if not raw_event_ids or not feature_generation_result:
        return {"status": "no_work", "rows": [], "context_rows": []}

    connection = connect_to_project_database()
    try:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                read_required_sql("024_select_live_gold_features_by_raw_event_ids.sql"),
                {
                    "raw_event_ids": raw_event_ids,
                    "feature_set_version": FEATURE_SET_VERSION,
                },
            )
            rows = cursor.fetchall()
            if not rows:
                return {"status": "features_not_ready", "rows": [], "context_rows": []}

            times = [row["open_time"] for row in rows]
            symbols = sorted({row["symbol"] for row in rows})
            cursor.execute(
                read_required_sql("025_select_gold_context_for_live_scoring.sql"),
                {
                    "symbols": symbols,
                    "feature_set_version": FEATURE_SET_VERSION,
                    "start_time": min(times) - pd.Timedelta(minutes=120),
                    "end_time": max(times),
                },
            )
            context_rows = cursor.fetchall()
    finally:
        connection.close()

    return {
        "status": "ready",
        "rows": [dict(row) for row in rows],
        "context_rows": [dict(row) for row in context_rows],
    }


def _prediction_event(row: dict, target: str, prediction, model_name: str,
                      model_version: str, confidence: float | None = None,
                      prediction_value: float | None = None, score: float | None = None) -> dict:
    """Build the common serializable event shape used by every scoring branch."""
    return {
        "event_type": target,
        "symbol": row["symbol"],
        "interval": row["interval"],
        "open_time": row["open_time"].isoformat(),
        "feature_set_version": row["feature_set_version"],
        "model_name": model_name,
        "model_version": str(model_version),
        "prediction": str(prediction),
        "prediction_value": prediction_value,
        "confidence": confidence,
        "score": score,
        "predicted_at": datetime.now(timezone.utc).isoformat(),
        "scoring_context": "live",
    }


def _load_joblib_model(target: str):
    """Load a checked-in starter artifact if this target has not reached MLflow."""
    env_name = f"{target.upper()}_STARTER_MODEL_PATH"
    default_path = Path(__file__).resolve().parents[2] / "ml" / "models" / "starter" / f"{target}.joblib"
    model_path = Path(os.getenv(env_name, str(default_path)))
    if not model_path.is_file():
        return None
    return joblib.load(model_path)


def _load_mlflow_model(target: str):
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return None, None
    mlflow.set_tracking_uri(tracking_uri)
    uri = _model_uri(target)
    try:
        # All registered champions are logged through MLflow's sklearn flavor.
        # Loading the estimator directly preserves predict_proba and feature
        # metadata needed by direction confidence and the feature contract.
        model = mlflow.sklearn.load_model(uri)
        version = uri.rsplit("/", 1)[-1]
        if "@" in version:
            registered = mlflow.MlflowClient().get_model_version_by_alias(
                MODEL_NAME_BY_TARGET[target], version.split("@", 1)[1]
            )
            version = str(registered.version)
        return model, version
    except Exception as error:
        logger.info("No loadable champion for %s (%s).", target, type(error).__name__)
        return None, None


def _score_supervised(rows: list[dict], target: str) -> list[dict]:
    model, version = _load_mlflow_model(target)
    if model is None:
        model = _load_joblib_model(target)
        version = "starter" if model is not None else None
    if model is None:
        return []

    output = []
    for row in rows:
        features = pd.DataFrame([[row[name] for name in MODEL_FEATURES]], columns=MODEL_FEATURES)
        raw_prediction = model.predict(features)[0]
        if target == "price_direction":
            try:
                numeric_prediction = float(raw_prediction)
            except (TypeError, ValueError):
                numeric_prediction = None
            if numeric_prediction is not None and numeric_prediction.is_integer():
                class_index = int(numeric_prediction)
                prediction = (
                    DIRECTION_CLASSES[class_index]
                    if 0 <= class_index < len(DIRECTION_CLASSES)
                    else str(raw_prediction).upper()
                )
            else:
                prediction = str(raw_prediction).upper()
            probabilities = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None
            confidence = float(max(probabilities)) if probabilities is not None else None
            output.append(_prediction_event(
                row, target, prediction, MODEL_NAME_BY_TARGET[target], version, confidence=confidence
            ))
        else:
            value = float(np.asarray(raw_prediction).reshape(-1)[0])
            # The XGBoost volatility model predicts log realized volatility.
            value = float(np.exp(np.clip(value, -50.0, 50.0)))
            output.append(_prediction_event(
                row, target, value, MODEL_NAME_BY_TARGET[target], version,
                prediction_value=value,
            ))
    return output


def predict_price_direction(selected: dict) -> dict:
    return {"status": "scored", "events": _score_supervised(selected.get("rows", []), "price_direction")}


def predict_volatility(selected: dict) -> dict:
    return {"status": "scored", "events": _score_supervised(selected.get("rows", []), "volatility")}


def classify_market_regime(selected: dict) -> dict:
    """Score current rows with a champion model or starter bundle, if available."""
    model_bundle, model_version = _load_mlflow_model("market_regime")
    if model_bundle is None:
        model_bundle = _load_joblib_model("market_regime")
        model_version = os.getenv("MARKET_REGIME_STARTER_VERSION", "starter")
    if model_bundle is None:
        return {"status": "model_unavailable", "events": []}

    context = pd.DataFrame(selected.get("context_rows", []))
    if context.empty:
        return {"status": "context_unavailable", "events": []}
    context["open_time"] = pd.to_datetime(context["open_time"], utc=True)
    context = context.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    regime_features = build_regime_features(context).dropna()
    keys = {
        (row["symbol"], row["interval"], pd.Timestamp(row["open_time"])): row
        for row in selected.get("rows", [])
    }
    is_bundle = isinstance(model_bundle, dict)
    scaler = model_bundle.get("scaler") if is_bundle else None
    estimator = model_bundle.get("model") if is_bundle else model_bundle
    names = model_bundle.get("names", {}) if is_bundle else {}
    if not names and model_version and os.getenv("MLFLOW_TRACKING_URI"):
        try:
            registered = mlflow.MlflowClient().get_model_version(
                MODEL_NAME_BY_TARGET["market_regime"], str(model_version)
            )
            names = {
                int(key): value
                for key, value in json.loads(registered.tags.get("cluster_names", "{}")).items()
            }
        except Exception as error:
            logger.info("Regime cluster names unavailable (%s).", type(error).__name__)
    events = []
    for index, feature_row in regime_features.iterrows():
        source = context.loc[index]
        key = (source["symbol"], source["interval"], pd.Timestamp(source["open_time"]))
        row = keys.get(key)
        if row is None:
            continue
        matrix = feature_row[REGIME_FEATURES].to_frame().T
        if scaler is not None:
            matrix = scaler.transform(matrix)
        cluster_value = estimator.predict(matrix)[0]
        if isinstance(cluster_value, str) and not cluster_value.isdigit():
            regime_name = cluster_value
        else:
            cluster = int(cluster_value)
            regime_name = names.get(cluster, f"cluster_{cluster}")
        events.append(_prediction_event(
            row, "market_regime", regime_name,
            "market_regime_classifier", model_version,
            confidence=None,
        ))
    return {"status": "scored", "events": events}


def score_live_anomalies(selected: dict) -> dict:
    """Use the registered detector, falling back to causal rules at cold start."""
    context = pd.DataFrame(selected.get("context_rows", []))
    targets = selected.get("rows", [])
    if context.empty or not targets:
        return {"status": "no_work", "events": []}

    context["open_time"] = pd.to_datetime(context["open_time"], utc=True)
    model, model_version = _load_mlflow_model("anomaly")
    if model is not None:
        matrix = context.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
        scores = -model.score_samples(matrix)
        threshold = float(getattr(model, "anomaly_threshold_", np.inf))
        anomalous = scores >= threshold
        anomalies = context.loc[anomalous].copy()
        anomalies["anomaly_score"] = scores[anomalous]
        anomalies["reason"] = "isolation_forest_score_exceeded_threshold"
        anomalies["model_name"] = MODEL_NAME_BY_TARGET["anomaly"]
        anomalies["model_version"] = model_version
    else:
        from ml.anomalies.isolation_forest.rules import RuleConfig, score_rule_anomalies

        anomalies = score_rule_anomalies(context, RuleConfig())
    target_keys = {
        (row["symbol"], row["interval"], pd.Timestamp(row["open_time"]))
        for row in targets
    }
    events = []
    for anomaly in anomalies.itertuples(index=False):
        key = (anomaly.symbol, anomaly.interval, pd.Timestamp(anomaly.open_time))
        if key not in target_keys:
            continue
        source = next(row for row in targets if (row["symbol"], row["interval"], pd.Timestamp(row["open_time"])) == key)
        events.append(_prediction_event(
            source, "anomaly", "detected", str(anomaly.model_name),
            str(anomaly.model_version), score=float(anomaly.anomaly_score),
        ) | {"reason": anomaly.reason})
    return {"status": "scored", "events": events}


def combine_prediction_events(*branch_results: dict) -> list[dict]:
    """Collect outputs from four branches into the common publication batch."""
    return [event for result in branch_results for event in result.get("events", [])]


def publish_prediction_events(events: list[dict]) -> dict:
    """Publish prediction records as keyed JSON messages to Kafka."""
    if not events:
        return {"status": "no_events", "events": []}
    from confluent_kafka import Producer

    topic = os.getenv("KAFKA_TOPIC_PREDICTIONS", "market.processed.predictions")
    producer = Producer({
        "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092"),
        "enable.idempotence": True,
        "acks": "all",
    })
    errors = []
    for event in events:
        key = "|".join((event["event_type"], event["symbol"], event["interval"],
                        event["open_time"], event["model_name"], event["model_version"]))
        event["event_id"] = key
        producer.produce(
            topic,
            key=key,
            value=json.dumps(event, separators=(",", ":")),
            on_delivery=lambda error, message: errors.append(str(error)) if error else None,
        )
    pending = producer.flush(30)
    if pending or errors:
        raise RuntimeError(f"Prediction Kafka publish incomplete: pending={pending}, errors={errors[:1]}")
    return {"status": "published", "topic": topic, "events": events}


def save_prediction_history(published: dict) -> dict:
    """Persist published predictions and anomaly results using numbered SQL."""
    events = published.get("events", [])
    if not events:
        return {"status": published.get("status", "no_events"), "stored": 0}

    prediction_rows = []
    anomaly_rows = []
    for event in events:
        base = {
            "symbol": event["symbol"],
            "interval": event["interval"],
            "open_time": event["open_time"],
            "feature_set_version": event["feature_set_version"],
            "model_name": event["model_name"],
            "model_version": event["model_version"],
            "scoring_context": event["scoring_context"],
        }
        if event["event_type"] == "anomaly":
            anomaly_rows.append({**base, "anomaly_score": event["score"], "reason": event.get("reason"), "mlflow_run_id": None})
        else:
            prediction_rows.append({
                **base,
                "prediction": event["prediction"],
                "prediction_value": event.get("prediction_value"),
                "confidence": event.get("confidence"),
            })

    connection = connect_to_project_database()
    try:
        with connection.cursor() as cursor:
            if prediction_rows:
                cursor.executemany(
                    read_required_sql("020_upsert_market_prediction.sql"), prediction_rows
                )
            if anomaly_rows:
                cursor.executemany(
                    read_required_sql("021_upsert_market_anomaly.sql"), anomaly_rows
                )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {"status": "stored", "stored": len(events)}
