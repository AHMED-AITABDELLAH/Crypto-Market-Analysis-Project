"""Lightweight FastAPI service that keeps the four live ML models warm in memory.

Airflow's four parallel prediction tasks stay intact in the DAG and simply POST
their selected feature rows here over HTTP instead of re-importing ML libraries
and reloading models from disk/MLflow on every single minute.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os

from fastapi import FastAPI, HTTPException

# Ensure this service always scores in-process instead of calling itself.
os.environ["PREDICTION_API_URL"] = ""

from services.predictions import live_prediction_service as lps

logger = logging.getLogger("prediction_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

TARGETS = ("price_direction", "volatility", "market_regime", "anomaly")
SCORERS = {
    "price_direction": lps.predict_price_direction,
    "volatility": lps.predict_volatility,
    "market_regime": lps.classify_market_regime,
    "anomaly": lps.score_live_anomalies,
}


def _parse_open_time(value):
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return value


def _normalize_selected(payload: dict) -> dict:
    """Ensure ISO timestamp strings received over JSON are datetime objects."""
    rows = []
    for row in payload.get("rows", []):
        copied = dict(row)
        if "open_time" in copied:
            copied["open_time"] = _parse_open_time(copied["open_time"])
        rows.append(copied)
    context_rows = []
    for row in payload.get("context_rows", []):
        copied = dict(row)
        if "open_time" in copied:
            copied["open_time"] = _parse_open_time(copied["open_time"])
        context_rows.append(copied)
    return {
        "status": payload.get("status", "ready"),
        "rows": rows,
        "context_rows": context_rows,
    }


def _warm_all_models() -> dict[str, dict]:
    """Import ML stack once and preload all four models into memory."""
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import xgboost  # noqa: F401

    from ml.features.feature_engineering import MODEL_FEATURES  # noqa: F401
    from ml.models.anomaly.rule_based.model import RuleConfig  # noqa: F401
    from ml.models.direction.target import CLASS_NAMES  # noqa: F401
    from ml.models.regime.data import REGIME_FEATURES  # noqa: F401

    summary = {}
    for target in TARGETS:
        entry = lps.load_model_cached(target, force_refresh=True)
        summary[target] = {
            "loaded": entry["model"] is not None,
            "version": entry["version"],
            "source": entry["source"],
        }
        logger.info(
            "Preloaded %s -> source=%s version=%s loaded=%s",
            target,
            entry["source"],
            entry["version"],
            entry["model"] is not None,
        )
    return summary


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _warm_all_models()
    yield


app = FastAPI(title="Crypto Market Prediction API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {
            target: {
                "loaded": entry["model"] is not None,
                "version": entry["version"],
                "source": entry["source"],
            }
            for target, entry in lps.get_model_cache_status().items()
        },
    }


@app.post("/reload")
def reload_models():
    """Refresh cached models from MLflow / local fallback artifacts."""
    return {"status": "reloaded", "models": _warm_all_models()}


@app.post("/predict/{target}")
def predict(target: str, payload: dict):
    scorer = SCORERS.get(target)
    if scorer is None:
        raise HTTPException(status_code=404, detail=f"Unknown target: {target}")
    selected = _normalize_selected(payload)
    return scorer(selected)
