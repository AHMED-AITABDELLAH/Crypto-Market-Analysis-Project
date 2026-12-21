"""Final holdout evaluation for the Logistic Regression candidate."""
from ml.evaluation.direction_evaluation import evaluate_classifier

def evaluate_test(model, X_test, y_test):
    """Report metrics on the untouched chronological test split."""
    return evaluate_classifier(model, X_test, y_test)
