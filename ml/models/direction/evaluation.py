"""Classification metrics shared by the direction model candidates."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score

from ml.models.direction.target import CLASS_NAMES


def classification_metrics(actual, probabilities) -> dict[str, float]:
    values = np.asarray(actual, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape != (len(values), len(CLASS_NAMES)) or len(values) == 0:
        raise ValueError("probabilities must have one column per direction class and non-empty rows")
    predicted = probs.argmax(axis=1)
    result = {
        "macro_f1": float(f1_score(values, predicted, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(values, predicted)),
        "precision_macro": float(precision_score(values, predicted, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(values, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(values, probs, labels=list(range(len(CLASS_NAMES))))),
    }
    if set(np.unique(values)) == set(range(len(CLASS_NAMES))):
        result["roc_auc_macro_ovr"] = float(
            roc_auc_score(values, probs, labels=list(range(len(CLASS_NAMES))), multi_class="ovr", average="macro")
        )
    return result
