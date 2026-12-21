"""Shared regression metrics for the volatility prediction task."""

from __future__ import annotations

import numpy as np

__all__ = ["regression_metrics"]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate scale-preserving regression metrics without extra dependencies."""
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if len(actual_values) == 0 or len(actual_values) != len(predicted_values):
        raise ValueError("actual and predicted arrays must have the same non-zero length")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("metrics require finite actual and predicted values")
    residual = actual_values - predicted_values
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    total_sum_squares = float(np.sum(np.square(actual_values - np.mean(actual_values))))
    r2 = float(1.0 - np.sum(np.square(residual)) / total_sum_squares) if total_sum_squares else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}
