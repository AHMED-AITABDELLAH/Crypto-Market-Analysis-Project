"""Future direction labels for the direction classifiers."""

import numpy as np
import pandas as pd

from ml.config import DEADBAND_PCT, DIRECTION_CLASSES, HORIZON_MIN

CLASS_TO_INT = {name: i for i, name in enumerate(DIRECTION_CLASSES)}


def make_labels(df: pd.DataFrame) -> pd.Series:
    """Label each symbol independently from its future close price."""
    labels = pd.Series(np.nan, index=df.index, dtype="object")
    for _, positions in df.groupby("symbol", sort=False).groups.items():
        close = df.loc[positions, "close_price"]
        future_return = close.shift(-HORIZON_MIN) / close - 1.0
        symbol_labels = pd.Series(np.nan, index=positions, dtype="object")
        symbol_labels.loc[future_return <= -DEADBAND_PCT] = "DOWN"
        symbol_labels.loc[future_return.abs() < DEADBAND_PCT] = "SIDEWAYS"
        symbol_labels.loc[future_return >= DEADBAND_PCT] = "UP"
        labels.loc[positions] = symbol_labels
    return labels
