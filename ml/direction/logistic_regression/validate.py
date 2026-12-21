"""Validation metrics for the Logistic Regression direction candidate."""
from ml.evaluation.direction_evaluation import evaluate_classifier

def validate(model, X_validation, y_validation):
    """Score this candidate on validation rows used for model selection."""
    return evaluate_classifier(model, X_validation, y_validation)
