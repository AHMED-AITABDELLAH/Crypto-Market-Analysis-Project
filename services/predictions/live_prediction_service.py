"""Live scoring adapters for the four output branches in the realtime DAG.

Heavy ML dependencies (mlflow, pandas, numpy, joblib, ml.*) are imported lazily
inside the functions that need them so lightweight tasks (combine, publish,
save) avoid paying the full ML import overhead in each Airflow subprocess.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from services.database.connection import (
    connect_to_project_database,
    read_required_sql,
)

logger = logging.getLogger(__name__)
MODEL_NAME_BY_TARGET = {
    "price_direction": os.getenv("PRICE_DIRECTION_MODEL_NAME", "direction_xgboost_classifier"),
    "volatility": os.getenv("VOLATILITY_MODEL_NAME", "xgboost_volatility_regressor"),
    "market_regime": os.getenv("MARKET_REGIME_MODEL_NAME", "kmeans_market_regime"),
    "anomaly": os.getenv("ANOMALY_MODEL_NAME", "isolation_forest_market_anomaly_detector"),
}
INITIAL_ARTIFACT_DIR_BY_TARGET = {
    "price_direction": "direction-xgboost-v1",
    "volatility": "volatility-xgb-v1",
    "market_regime": "regime-kmeans-v1",
    "anomaly": "isolation-forest-v1",
}
_INITIAL_MODELS_ROOT = Path(__file__).resolve().parents[2] / "ml" / "artifacts" / "initial_models"


def _model_uri(target: str) -> str:
    """Use an explicitly configured MLflow champion URI when available."""
    env_name = f"{target.upper()}_MODEL_URI"
    return os.getenv(env_name, f"models:/{MODEL_NAME_BY_TARGET[target]}@champion")


def select_live_feature_rows(raw_event_ids: list[int], feature_generation_result) -> dict:
    """Select ready Gold rows for this run and a bounded history for rolling scorers."""
    if not raw_event_ids or not feature_generation_result:
        return {"status": "no_work", "rows": [], "context_rows": []}

    from psycopg.rows import dict_row

    from ml.features.feature_engineering import FEATURE_SET_VERSION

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
                    "start_time": min(times) - timedelta(minutes=120),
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


def _load_registered_model_dir(model_dir: Path):
    """Load an MLflow model directory produced by All-ml-models (sklearn or xgboost)."""
    if not model_dir.is_dir():
        return None
    try:
        if (model_dir / "model.ubj").is_file():
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(model_dir / "model.ubj"))
            return booster
        if (model_dir / "model.pkl").is_file():
            import joblib

            return joblib.load(model_dir / "model.pkl")
    except Exception as error:
        logger.warning(
            "Failed to load local model artifact from %s (%s: %s).",
            model_dir,
            type(error).__name__,
            error,
        )
    return None


def _load_local_fallback_model(target: str):
    """Load a checked-in initial model artifact if MLflow has no champion."""
    env_name = f"{target.upper()}_STARTER_MODEL_PATH"
    explicit_path = os.getenv(env_name)
    if explicit_path:
        path = Path(explicit_path)
        if path.is_dir():
            return _load_registered_model_dir(path)
        if path.is_file():
            try:
                import joblib

                return joblib.load(path)
            except Exception as error:
                logger.warning(
                    "Failed to load local starter artifact from %s (%s: %s).",
                    path,
                    type(error).__name__,
                    error,
                )
                return None
        return None

    artifact_dir = INITIAL_ARTIFACT_DIR_BY_TARGET.get(target)
    if artifact_dir:
        registered_dir = _INITIAL_MODELS_ROOT / artifact_dir / "registered_model"
        model = _load_registered_model_dir(registered_dir)
        if model is not None:
            return model
    return None


def _load_mlflow_model(target: str):
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return None, None
    import importlib

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    uri = _model_uri(target)
    model = None
    for loader_name in ("sklearn", "xgboost"):
        try:
            loader = getattr(mlflow, loader_name, None) or importlib.import_module(
                f"mlflow.{loader_name}"
            )
            model = loader.load_model(uri)
            break
        except Exception:
            continue
    if model is None:
        logger.info("No loadable champion for %s at %s.", target, uri)
        return None, None

    version = uri.rsplit("/", 1)[-1]
    if "@" in version:
        try:
            registered = mlflow.MlflowClient().get_model_version_by_alias(
                MODEL_NAME_BY_TARGET[target], version.split("@", 1)[1]
            )
            version = str(registered.version)
        except Exception as error:
            logger.info("Could not resolve champion version for %s (%s).", target, type(error).__name__)
    return model, version


def _predict_raw(model, features):
    """Run prediction on either an xgboost.Booster or a scikit-learn estimator."""
    if type(model).__name__ == "Booster" and type(model).__module__.startswith("xgboost"):
        import xgboost as xgb

        matrix = xgb.DMatrix(features, feature_names=list(features.columns))
        return model.predict(matrix)
    return model.predict(features)


def _score_supervised(rows: list[dict], target: str) -> list[dict]:
    if not rows:
        return []
    model, version = _load_mlflow_model(target)
    if model is None:
        model = _load_local_fallback_model(target)
        version = INITIAL_ARTIFACT_DIR_BY_TARGET.get(target, "starter") if model is not None else None
    if model is None:
        return []

    import numpy as np
    import pandas as pd

    from ml.features.feature_engineering import MODEL_FEATURES
    from ml.models.direction.target import CLASS_NAMES as DIRECTION_CLASSES

    model_name = MODEL_NAME_BY_TARGET[target]
    output = []
    for row in rows:
        features = pd.DataFrame([[row[name] for name in MODEL_FEATURES]], columns=MODEL_FEATURES)
        raw_prediction = _predict_raw(model, features)
        if target == "price_direction":
            arr = np.asarray(raw_prediction)
            confidence = None
            if arr.ndim == 2 and arr.shape[1] == len(DIRECTION_CLASSES):
                class_index = int(np.argmax(arr[0]))
                prediction = DIRECTION_CLASSES[class_index]
                confidence = float(np.max(arr[0]))
            else:
                scalar = arr.reshape(-1)[0]
                try:
                    numeric_prediction = float(scalar)
                except (TypeError, ValueError):
                    numeric_prediction = None
                if numeric_prediction is not None and numeric_prediction.is_integer():
                    class_index = int(numeric_prediction)
                    prediction = (
                        DIRECTION_CLASSES[class_index]
                        if 0 <= class_index < len(DIRECTION_CLASSES)
                        else str(scalar).upper()
                    )
                else:
                    prediction = str(scalar).upper()
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features)[0]
                    confidence = float(np.max(probabilities))
            output.append(_prediction_event(
                row, target, prediction, model_name, version, confidence=confidence
            ))
        else:
            # All-ml-models volatility models predict unannualized decimal volatility directly.
            value = float(np.maximum(0.0, np.asarray(raw_prediction, dtype=float).reshape(-1)[0]))
            output.append(_prediction_event(
                row, target, value, model_name, version,
                prediction_value=value,
            ))
    return output


def predict_price_direction(selected: dict) -> dict:
    return {"status": "scored", "events": _score_supervised(selected.get("rows", []), "price_direction")}


def predict_volatility(selected: dict) -> dict:
    return {"status": "scored", "events": _score_supervised(selected.get("rows", []), "volatility")}


def classify_market_regime(selected: dict) -> dict:
    """Score current rows with a champion model or initial artifact bundle."""
    model_bundle, model_version = _load_mlflow_model("market_regime")
    if model_bundle is None:
        model_bundle = _load_local_fallback_model("market_regime")
        model_version = os.getenv(
            "MARKET_REGIME_STARTER_VERSION",
            INITIAL_ARTIFACT_DIR_BY_TARGET["market_regime"],
        )
    if model_bundle is None:
        return {"status": "model_unavailable", "events": []}

    import pandas as pd

    from ml.models.regime.data import REGIME_FEATURES, build_regime_features

    context = pd.DataFrame(selected.get("context_rows", []))
    if context.empty:
        return {"status": "context_unavailable", "events": []}
    context["open_time"] = pd.to_datetime(context["open_time"], utc=True)
    context = context.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    try:
        regime_features = build_regime_features(context)
    except ValueError as error:
        logger.info("Regime context not ready (%s).", error)
        return {"status": "context_unavailable", "events": []}

    keys = {
        (row["symbol"], row["interval"], pd.Timestamp(row["open_time"])): row
        for row in selected.get("rows", [])
    }
    model_name = MODEL_NAME_BY_TARGET["market_regime"]
    is_bundle = isinstance(model_bundle, dict)
    scaler = model_bundle.get("scaler") if is_bundle else None
    estimator = model_bundle.get("model") if is_bundle else model_bundle
    names = model_bundle.get("names", {}) if is_bundle else {}
    if not names and model_version and os.getenv("MLFLOW_TRACKING_URI"):
        try:
            import mlflow

            registered = mlflow.MlflowClient().get_model_version(
                model_name, str(model_version)
            )
            names = {
                int(key): value
                for key, value in json.loads(registered.tags.get("cluster_names", "{}")).items()
            }
        except Exception as error:
            logger.info("Regime cluster names unavailable (%s).", type(error).__name__)
    events = []
    for _, feature_row in regime_features.iterrows():
        key = (
            feature_row["symbol"],
            feature_row["interval"],
            pd.Timestamp(feature_row["open_time"]),
        )
        row = keys.get(key)
        if row is None:
            continue
        matrix = feature_row[REGIME_FEATURES].to_frame().T.to_numpy(dtype=float)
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
            model_name, model_version,
            confidence=None,
        ))
    return {"status": "scored", "events": events}


def score_live_anomalies(selected: dict) -> dict:
    """Use the registered detector or initial artifact, falling back to causal rules."""
    targets = selected.get("rows", [])
    context_rows = selected.get("context_rows", [])
    if not context_rows or not targets:
        return {"status": "no_work", "events": []}

    import numpy as np
    import pandas as pd

    from ml.features.feature_engineering import MODEL_FEATURES
    from ml.models.anomaly.rule_based.model import RuleConfig, score_rule_anomalies

    context = pd.DataFrame(context_rows)
    context["open_time"] = pd.to_datetime(context["open_time"], utc=True)
    model, model_version = _load_mlflow_model("anomaly")
    if model is None:
        model = _load_local_fallback_model("anomaly")
        model_version = INITIAL_ARTIFACT_DIR_BY_TARGET["anomaly"] if model is not None else None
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
