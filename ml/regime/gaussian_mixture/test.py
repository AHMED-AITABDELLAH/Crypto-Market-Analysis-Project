"""Final holdout metrics for a fitted regime candidate."""
from ml.evaluation.regime_evaluation import clustering_metrics

def evaluate_test(model, X_test):
    """Report clustering metrics on the chronological test partition."""
    return clustering_metrics(X_test, model.predict(X_test))
