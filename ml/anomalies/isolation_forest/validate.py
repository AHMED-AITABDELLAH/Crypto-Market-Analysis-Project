"""Validation helpers for the anomaly detector's rule-agreement selection."""
from .trainer import _jaccard, _key_set

def validation_agreement(predicted, reference):
    """Return Jaccard agreement with the rule proxy on validation data."""
    return _jaccard(_key_set(predicted), _key_set(reference))
