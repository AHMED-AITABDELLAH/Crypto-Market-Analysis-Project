"""Shared helpers for running ml/ trainers and promoting MLflow champions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any


def run_trainer_module(module_name: str, extra_args: list[str] | None = None) -> dict[str, Any]:
    """Execute an ml/ trainer module in a subprocess and parse its JSON result line."""
    command = [sys.executable, "-m", module_name, *(extra_args or [])]
    env = os.environ.copy()
    # Prevent BLAS/OpenMP thread oversubscription inside Docker containers.
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"Trainer {module_name} failed (exit {completed.returncode}): {details[-1000:]}")

    for line in reversed(completed.stdout.splitlines()):
        text = line.strip()
        if text.startswith("{") and text.endswith("}"):
            return json.loads(text)
    raise RuntimeError(f"Trainer {module_name} exited 0 but emitted no JSON summary line.")


def _extract_metric(candidate: dict[str, Any], metric_keys: str | tuple[str, ...]) -> tuple[str, float] | None:
    keys = (metric_keys,) if isinstance(metric_keys, str) else metric_keys
    metrics = candidate.get("validation_metrics") or candidate.get("metrics") or {}
    for key in keys:
        if key in metrics and metrics[key] is not None:
            return key, float(metrics[key])
    return None


def _register_and_set_champion_alias(candidate: dict[str, Any]) -> str:
    import mlflow

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not configured for model promotion.")
    mlflow.set_tracking_uri(tracking_uri)
    model_name = str(candidate["model_name"])
    model_version = candidate.get("registered_model_version")
    if not model_version:
        model_uri = candidate.get("model_uri")
        if not model_uri:
            raise ValueError(f"Candidate {model_name} has neither registered_model_version nor model_uri.")
        registered = mlflow.register_model(str(model_uri), model_name)
        model_version = str(registered.version)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, "champion", str(model_version))
    return str(model_version)


def promote_best_candidate(
    candidates: list[dict[str, Any]],
    *,
    metric_key: str | tuple[str, ...],
    higher_is_better: bool = True,
    task_name: str,
) -> dict[str, Any]:
    """Compare trained candidates by validation metric and set the MLflow champion alias."""
    valid = []
    for candidate in candidates:
        if not candidate or not candidate.get("model_name"):
            continue
        if not candidate.get("registered_model_version") and not candidate.get("model_uri"):
            continue
        extracted = _extract_metric(candidate, metric_key)
        if extracted is not None:
            found_key, score = extracted
            valid.append((score, found_key, candidate))

    if not valid:
        raise ValueError(
            f"No eligible candidates with metric '{metric_key}' found for {task_name}."
        )

    winner_score, winner_metric, winner = (max if higher_is_better else min)(valid, key=lambda item: item[0])
    winner_version = _register_and_set_champion_alias(winner)
    return {
        "status": "promoted",
        "task": task_name,
        "metric": winner_metric,
        "score": float(winner_score),
        "model_name": str(winner["model_name"]),
        "model_version": winner_version,
        "mlflow_run_id": winner.get("mlflow_run_id"),
        "candidate_count": len(valid),
    }


def promote_single_model(candidate: dict[str, Any], *, task_name: str) -> dict[str, Any]:
    """Assign the MLflow champion alias to a single evaluated model version."""
    model_name = candidate.get("model_name") if candidate else None
    if not model_name or (not candidate.get("registered_model_version") and not candidate.get("model_uri")):
        raise ValueError(f"Missing model_name or model version/URI for {task_name}.")
    model_version = _register_and_set_champion_alias(candidate)
    return {
        "status": "promoted",
        "task": task_name,
        "model_name": str(model_name),
        "model_version": model_version,
        "mlflow_run_id": candidate.get("mlflow_run_id"),
    }
