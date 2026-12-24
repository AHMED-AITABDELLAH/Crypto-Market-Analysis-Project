"""Cautionary rule labels used only as a circular regime-coherence diagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd


def reference_labels(features: pd.DataFrame) -> np.ndarray:
    """Create bull/bear × high/low-volatility reference groups, not ground truth."""
    required = {"regime_return", "regime_vol"}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"regime features missing columns: {', '.join(sorted(missing))}")
    median_volatility = features["regime_vol"].median()
    return (
        (features["regime_return"].gt(0).astype(int) * 2)
        + features["regime_vol"].gt(median_volatility).astype(int)
    ).to_numpy(dtype=int)
