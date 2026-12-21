"""Classification metrics for direction models."""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import DIRECTION_CLASSES


def evaluate_classifier(model, X, y_true) -> dict:
    """Return the agreed multiclass metrics from class probabilities."""
    probabilities = model.predict_proba(X)
    predictions = probabilities.argmax(axis=1)
    labels = list(range(len(DIRECTION_CLASSES)))
    return {
        "macro_f1": f1_score(y_true, predictions, average="macro"),
        "accuracy": accuracy_score(y_true, predictions),
        "precision_macro": precision_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, predictions, average="macro", zero_division=0
        ),
        "roc_auc_macro_ovr": roc_auc_score(
            y_true, probabilities, multi_class="ovr", average="macro", labels=labels
        ),
        "log_loss": log_loss(y_true, probabilities, labels=labels),
    }


def print_final_report(model, X_test, y_test) -> None:
    """Print final test metrics, confusion matrix, and class report."""
    predictions = model.predict_proba(X_test).argmax(axis=1)
    metrics = evaluate_classifier(model, X_test, y_test)
    print("\n================ FINAL TEST METRICS ================")
    for name, value in metrics.items():
        print(f"  {name:20s}: {value:.4f}")
    print(f"\nConfusion matrix (rows=true, columns=predicted) {DIRECTION_CLASSES}:")
    print(confusion_matrix(y_test, predictions, labels=list(range(len(DIRECTION_CLASSES)))))
    print(classification_report(y_test, predictions, target_names=DIRECTION_CLASSES, digits=4))


__all__ = ["evaluate_classifier", "print_final_report"]
