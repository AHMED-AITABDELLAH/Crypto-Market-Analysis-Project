"""Final holdout metrics for a volatility candidate."""
from ml.volatility.xgboost.trainer import regression_metrics

def evaluate_test(actual, predicted):
    """Calculate final metrics on the untouched test rows."""
    return regression_metrics(actual, predicted)
