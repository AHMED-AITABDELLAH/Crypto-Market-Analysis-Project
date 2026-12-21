"""Build leakage-aware datasets for both direction classifiers."""

import pandas as pd

from ml.config import HORIZON_MIN
from ml.data.prepare_data import split_chronological
from ml.features.feature_engineering import MODEL_FEATURES
from ml.targets.direction_target import CLASS_TO_INT, make_labels


def make_direction_dataset(df: pd.DataFrame) -> dict:
    data = df.assign(label_str=make_labels(df))
    data = data[data["label_str"].notna()].copy()
    data["label"] = data["label_str"].map(CLASS_TO_INT).astype(int)
    train, val, test = split_chronological(data, purge=HORIZON_MIN)
    return {
        "X_train": train[MODEL_FEATURES], "y_train": train["label"],
        "X_val": val[MODEL_FEATURES], "y_val": val["label"],
        "X_test": test[MODEL_FEATURES], "y_test": test["label"],
        "test_times": test["open_time"],
    }
