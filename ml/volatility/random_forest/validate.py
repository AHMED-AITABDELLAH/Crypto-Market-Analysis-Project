"""Validation metric helpers for the Random Forest volatility candidate."""
from ml.evaluation.volatility_evaluation import regression_metrics

def validate(actual, predicted):
    """Calculate regression metrics on validation rows."""
    return regression_metrics(actual, predicted)
