"""
Évaluation de la direction — plan de métriques demandé :
    PRINCIPALES : Macro F1 (insensible au déséquilibre : moyenne des F1 des
                  3 classes, chaque classe pèse 1/3), Accuracy (référence
                  globale, trompeuse si déséquilibre).
    SECONDAIRES : Precision/Recall par classe, ROC-AUC (one-vs-rest, macro),
                  Log Loss (pénalise les proba mal calibrées, pas seulement
                  l'argmax).
Les métriques FINALES sont calculées sur le TEST uniquement, une seule fois.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, log_loss,
                             confusion_matrix, classification_report)

from ml.config import DIRECTION_CLASSES


def evaluate_classifier(model, X, y_true) -> dict:
    """probas -> argmax pour la classe prédite ; toutes les métriques du plan."""
    proba = model.predict_proba(X)                 # shape (n, 3)
    y_pred = proba.argmax(axis=1)

    return {
        "macro_f1":  f1_score(y_true, y_pred, average="macro"),
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro":    recall_score(y_true, y_pred, average="macro", zero_division=0),
        # one-vs-rest : une courbe ROC par classe (vs les 2 autres), moyenne macro
        "roc_auc_macro_ovr": roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro",
            labels=list(range(len(DIRECTION_CLASSES)))),
        "log_loss": log_loss(y_true, proba,
                             labels=list(range(len(DIRECTION_CLASSES)))),
    }


def print_final_report(model, X_test, y_test) -> None:
    """Rapport final lisible : métriques + matrice de confusion + par classe."""
    y_pred = model.predict_proba(X_test).argmax(axis=1)
    m = evaluate_classifier(model, X_test, y_test)
    print("\n================ MÉTRIQUES FINALES (TEST) ================")
    for k, v in m.items():
        print(f"  {k:20s}: {v:.4f}")
    print("\nMatrice de confusion (lignes=vrai, colonnes=prédit) "
          f"{DIRECTION_CLASSES} :")
    print(confusion_matrix(y_test, y_pred,
                           labels=list(range(len(DIRECTION_CLASSES)))))
    print(classification_report(y_test, y_pred,
                                target_names=DIRECTION_CLASSES, digits=4))