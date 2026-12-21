"""Validation metrics for the Gaussian Mixture regime candidate."""
from ml.evaluation.regime_evaluation import clustering_metrics

def validate(model, X_validation):
    """Measure validation silhouette without consulting the test partition."""
    labels = model.predict(X_validation)
    return clustering_metrics(X_validation, labels)
