"""Validation metric helpers for the XGBoost volatility candidate."""
from ml.volatility.xgboost.trainer import regression_metrics

def validate(actual, predicted):
    """Calculate regression metrics on validation rows."""
    return regression_metrics(actual, predicted)
