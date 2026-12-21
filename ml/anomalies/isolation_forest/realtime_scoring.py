"""Downstream anomaly scoring for already-closed, feature-ready candles."""

from __future__ import annotations

import logging
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from ml.anomalies.isolation_forest.data import load_ready_anomaly_features
from ml.anomalies.isolation_forest.trainer import MODEL_NAME as ISOLATION_FOREST_MODEL_NAME
from ml.anomalies.isolation_forest.rules import RULE_MODEL_NAME, RuleConfig, score_rule_anomalies
from ml.anomalies.isolation_forest.store import write_market_anomalies
from ml.features.feature_engineering import MODEL_FEATURES
from ml.tracking.model_registry import mlflow_flavor
from ml.anomalies.isolation_forest.rule_replay import records_from_anomalies

logger = logging.getLogger(__name__)


def _rule_config() -> RuleConfig:
    return RuleConfig(
        lookback_candles=int(os.getenv("ANOMALY_RULE_LOOKBACK_CANDLES", "60")),
        min_history_candles=int(os.getenv("ANOMALY_RULE_MIN_HISTORY_CANDLES", "20")),
        high_volume_ratio=float(os.getenv("ANOMALY_RULE_HIGH_VOLUME_RATIO", "3.0")),
        low_volume_ratio=float(os.getenv("ANOMALY_RULE_LOW_VOLUME_RATIO", "0.25")),
        price_move_z_threshold=float(os.getenv("ANOMALY_RULE_PRICE_MOVE_Z", "4.0")),
        minimum_price_move=float(os.getenv("ANOMALY_RULE_MIN_PRICE_MOVE", "0.001")),
        model_version=os.getenv("ANOMALY_RULES_VERSION", "v1"),
    )


def _load_registered_detector(model_name: str, version: str):
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not configured")
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow_flavor(mlflow, "sklearn").load_model(f"models:/{model_name}/{version}")
    threshold = getattr(model, "anomaly_threshold_", None)
    if threshold is None or not pd.notna(threshold):
        raise RuntimeError("registered Isolation Forest is missing its validation threshold")
    run_id = None
    try:
        client = mlflow.MlflowClient()
        run_id = client.get_model_version(model_name, version).run_id
    except Exception:
        logger.warning("Could not resolve the registered model source run ID")
    return model, float(threshold), run_id


def _target_key_set(keys: list[dict]) -> set[tuple[str, str, pd.Timestamp]]:
    return {
        (
            str(item["symbol"]).upper(),
            str(item["interval"]),
            pd.Timestamp(item["open_time"], tz="UTC")
            if pd.Timestamp(item["open_time"]).tzinfo is None
            else pd.Timestamp(item["open_time"]).tz_convert("UTC"),
        )
        for item in keys
    }


def score_anomaly_keys(
    keys: list[dict],
    *,
    scoring_context: str,
    config: RuleConfig | None = None,
) -> dict:
    if not keys:
        return {"status": "no_work", "rule_anomalies": 0, "isolation_forest_anomalies": 0}
    config = config or _rule_config()
    target_keys = _target_key_set(keys)
    symbols = sorted({key[0] for key in target_keys})
    start = min(key[2] for key in target_keys) - timedelta(minutes=config.lookback_candles)
    end = max(key[2] for key in target_keys)
    pieces = [
        load_ready_anomaly_features(
            symbol=symbol,
            start_time=start.to_pydatetime(),
            end_time=end.to_pydatetime(),
        )
        for symbol in symbols
    ]
    features = pd.concat([item for item in pieces if not item.empty], ignore_index=True) if any(
        not item.empty for item in pieces
    ) else pd.DataFrame()
    if features.empty:
        return {"status": "features_not_ready", "rule_anomalies": 0, "isolation_forest_anomalies": 0}

    feature_key_tuples = set(
        zip(
            features["symbol"].astype(str).str.upper(),
            features["interval"].astype(str),
            pd.to_datetime(features["open_time"], utc=True),
        )
    )
    scored_keys = target_keys & feature_key_tuples
    if not scored_keys:
        return {"status": "features_not_ready", "rule_anomalies": 0, "isolation_forest_anomalies": 0}

    rules = score_rule_anomalies(features, config)
    rules = rules.loc[
        pd.Series(
            list(zip(rules["symbol"].astype(str).str.upper(), rules["interval"].astype(str), rules["open_time"])),
            index=rules.index,
        ).isin(scored_keys)
    ].copy()
    records = records_from_anomalies(rules, context=scoring_context)

    isolation_count = 0
    isolation_status = "not_configured"
    version = os.getenv("ANOMALY_ISOLATION_FOREST_MODEL_VERSION", "").strip()
    if version:
        try:
            model, threshold, run_id = _load_registered_detector(ISOLATION_FOREST_MODEL_NAME, version)
            target_rows = features.loc[
                pd.Series(
                    list(zip(features["symbol"].astype(str).str.upper(), features["interval"].astype(str), features["open_time"])),
                    index=features.index,
                ).isin(scored_keys)
            ].copy()
            model_input = target_rows.loc[:, MODEL_FEATURES].apply(pd.to_numeric, errors="coerce")
            score = -model.score_samples(model_input)
            flagged = score >= threshold
            for row, anomaly_score in zip(target_rows.loc[flagged].itertuples(index=False), score[flagged]):
                records.append({
                    "symbol": row.symbol,
                    "interval": row.interval,
                    "open_time": row.open_time.to_pydatetime(),
                    "feature_set_version": row.feature_set_version,
                    "model_name": ISOLATION_FOREST_MODEL_NAME,
                    "model_version": version,
                    "anomaly_score": float(anomaly_score),
                    "reason": f"isolation_forest_score={anomaly_score:.8g};threshold={threshold:.8g}",
                    "scoring_context": scoring_context,
                    "mlflow_run_id": run_id,
                })
            isolation_count = int(np.sum(flagged))
            isolation_status = "loaded"
        except Exception as exc:
            isolation_status = f"fallback_{type(exc).__name__}"
            logger.warning(
                "Isolation Forest unavailable (%s); applying the rule-based fallback.",
                type(exc).__name__,
            )
    else:
        logger.warning("No pinned Isolation Forest version is configured; scoring rules only.")

    persisted = write_market_anomalies(records)
    return {
        "status": "scored",
        "feature_rows": len(scored_keys),
        "rule_anomalies": len(rules),
        "isolation_forest_anomalies": isolation_count,
        "isolation_forest_status": isolation_status,
        "isolation_forest_model_version": version or None,
        "persisted_anomalies": persisted,
        "scoring_context": scoring_context,
    }


