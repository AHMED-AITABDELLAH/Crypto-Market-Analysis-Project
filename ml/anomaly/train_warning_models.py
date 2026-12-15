"""
ml/anomaly/train_warning_models.py
==================================
Tâche EARLY WARNING : à la fin de la minute t, prédire la PROBABILITÉ qu'une
anomalie (proxy) se produise dans les 15 minutes suivantes — classification
binaire supervisée.

Deux candidats sur EXACTEMENT le même dataset, trackés dans l'expérience
MLflow "anomaly_warning" (un run par modèle, mêmes noms de métriques -> la
comparaison côte à côte fonctionne directement dans l'UI) :
  1. Régression Logistique — baseline linéaire, class_weight="balanced"
  2. XGBoost — arbres boostés, early stopping sur VAL, poids équilibrés

Métrique PRINCIPALE : PR-AUC (average_precision). Secondaires : ROC-AUC ;
precision/recall/F1 au seuil choisi sur VAL (JAMAIS sur test).

Lancer : python -m ml.anomaly.train_warning_models
"""

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.config import RANDOM_STATE
from ml.data.load_data import load_market_features
from ml.anomaly.prepare_dataset import ANOMALY_FEATURES, PROXY_RET_Q, PROXY_VOL_Z
from ml.anomaly.prepare_warning_dataset import make_anomaly_warning_dataset, WARNING_HORIZON

EXPERIMENT_NAME = "anomaly_warning"
# skops bloque par défaut les types "externes" à sklearn (même mécanisme que
# sklearn.tree._tree.Tree pour IsolationForest). XGBoost en apporte deux :
SKOPS_TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


# ---------------------------------------------------------------------------
# Outils d'évaluation (partagés par les deux candidats)
# ---------------------------------------------------------------------------
def tune_threshold_on_val(y_val, proba_val) -> tuple[float, float]:
    """Seuil de décision choisi UNIQUEMENT sur val (jamais sur test).
    Critère : F1 maximal le long de la courbe precision-recall de val.
    precision_recall_curve : prec/rec ont 1 point de plus que thresholds -> on
    n'utilise que les positions [:-1], qui correspondent aux seuils."""
    prec, rec, thr = precision_recall_curve(np.asarray(y_val), np.asarray(proba_val))
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def ranking_metrics(y_true, proba) -> dict:
    """Métriques SANS seuil : qualité pure du classement."""
    y_true = np.asarray(y_true).astype(int)
    res = {"pr_auc": float(average_precision_score(y_true, np.asarray(proba)))}
    res["roc_auc"] = (float(roc_auc_score(y_true, np.asarray(proba)))
                      if y_true.min() != y_true.max() else float("nan"))
    return res


def eval_at_threshold(name, y_true, proba, thr, label) -> dict:
    """precision/recall/F1/FPR + confusion AU SEUIL donné."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
    }
    print(f"===== EARLY WARNING — {name} ({label}) =====")
    print(f"  seuil={thr:.4f} | precision={res['precision']:.4f} | "
          f"recall={res['recall']:.4f} | F1={res['f1']:.4f} | FPR={res['fpr']:.4f}")
    print(f"  confusion : TP={tp:,} FP={fp:,} FN={fn:,} TN={tn:,}")
    return res


def log_common_params(extra: dict) -> None:
    mlflow.log_params({
        "horizon_min": WARNING_HORIZON,
        "purge_min": WARNING_HORIZON,
        "label": "max proxy in (t, t+15]",
        "proxy_ret_q": PROXY_RET_Q,
        "proxy_vol_z": PROXY_VOL_Z,
        **extra,
    })


# ---------------------------------------------------------------------------
# Entraînement des deux candidats
# ---------------------------------------------------------------------------
def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_market_features()
    ds = make_anomaly_warning_dataset(df)

    X_tr, y_tr = ds["train"]["X"], ds["train"]["y"]
    X_va, y_va = ds["val"]["X"], ds["val"]["y"]
    X_te, y_te = ds["test"]["X"], ds["test"]["y"]

    pos_rate = {
        "pos_rate_train": float((y_tr == 1).mean()),
        "pos_rate_val": float((y_va == 1).mean()),
        "pos_rate_test": float((y_te == 1).mean()),
    }
    common = {
        "n_features": len(ANOMALY_FEATURES),
        "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        **pos_rate,
    }
    results: dict[str, dict] = {}

    # ======================= Candidat 1 : Régression Logistique ===========
    with mlflow.start_run(run_name="warning_logreg") as run:
        pipe = Pipeline([
            # scaler fit sur TRAIN uniquement (il vit dans le pipeline -> loggé)
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(class_weight="balanced", max_iter=1000,
                                      random_state=RANDOM_STATE)),
        ])
        pipe.fit(X_tr, y_tr)
        proba_va = pipe.predict_proba(X_va)[:, 1]
        proba_te = pipe.predict_proba(X_te)[:, 1]

        thr, best_f1_val = tune_threshold_on_val(y_va, proba_va)
        m_va, m_te = ranking_metrics(y_va, proba_va), ranking_metrics(y_te, proba_te)
        e_te = eval_at_threshold("LogReg", y_te, proba_te, thr, "test")

        # Coefficients sur features STANDARDISÉES -> magnitudes comparables
        coefs = pd.Series(pipe.named_steps["lr"].coef_[0], index=ANOMALY_FEATURES)
        top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
        print("  top-8 |coefficients| : "
              + ", ".join(f"{k}={v:+.3f}" for k, v in top.head(8).items()))

        mlflow.log_params({
            "estimator": "LogisticRegression", "class_weight": "balanced",
            "max_iter": 1000, **common,
        })
        mlflow.log_metrics({
            "val_pr_auc": m_va["pr_auc"], "val_roc_auc": m_va["roc_auc"],
            "test_pr_auc": m_te["pr_auc"], "test_roc_auc": m_te["roc_auc"],
            "test_precision": e_te["precision"], "test_recall": e_te["recall"],
            "test_f1": e_te["f1"], "test_fpr": e_te["fpr"],
            "val_best_f1": best_f1_val, "decision_threshold": thr,
            "test_pr_auc_baseline": pos_rate["pos_rate_test"],
        })
        mlflow.set_tags({
            "task": "anomaly_warning", "model_family": "logreg",
            "status": "candidate", "eval_reference": "proxy_window_labels",
        })
        mlflow.sklearn.log_model(pipe, name="model", input_example=X_tr[:5])
        print(f"[mlflow] run_id={run.info.run_id}")

        results["LogReg"] = {"pr_auc_val": m_va["pr_auc"], "roc_auc_val": m_va["roc_auc"],
                             "pr_auc_test": m_te["pr_auc"], "roc_auc_test": m_te["roc_auc"],
                             "threshold": thr, "val_best_f1": best_f1_val,
                             **{f"test_{k}": v for k, v in e_te.items()}}

    # ======================= Candidat 2 : XGBoost =========================
    with mlflow.start_run(run_name="warning_xgboost") as run:
        # Déséquilibre de classes -> poids par échantillon (convention du projet,
        # comme la tâche Direction). On ne met PAS scale_pos_weight en plus.
        w = compute_sample_weight(class_weight="balanced", y=y_tr)
        clf = XGBClassifier(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=5,
            eval_metric="logloss",
            early_stopping_rounds=50,   # early stopping sur VAL uniquement
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        )
        clf.fit(X_tr, y_tr, sample_weight=w, eval_set=[(X_va, y_va)], verbose=False)
        print(f"[xgb] meilleur itération (early stopping) : {clf.best_iteration}")

        proba_va = clf.predict_proba(X_va)[:, 1]
        proba_te = clf.predict_proba(X_te)[:, 1]

        thr, best_f1_val = tune_threshold_on_val(y_va, proba_va)
        m_va, m_te = ranking_metrics(y_va, proba_va), ranking_metrics(y_te, proba_te)
        e_te = eval_at_threshold("XGBoost", y_te, proba_te, thr, "test")

        imp = pd.Series(clf.feature_importances_, index=ANOMALY_FEATURES)
        top = imp.sort_values(ascending=False)
        print("  top-8 importances : "
              + ", ".join(f"{k}={v:.3f}" for k, v in top.head(8).items()))

        mlflow.log_params({
            "estimator": "XGBClassifier", "n_estimators": 600, "learning_rate": 0.05,
            "max_depth": 6, "subsample": 0.9, "colsample_bytree": 0.9,
            "min_child_weight": 5, "early_stopping_rounds": 50,
            "best_iteration": int(clf.best_iteration), **common,
        })
        mlflow.log_metrics({
            "val_pr_auc": m_va["pr_auc"], "val_roc_auc": m_va["roc_auc"],
            "test_pr_auc": m_te["pr_auc"], "test_roc_auc": m_te["roc_auc"],
            "test_precision": e_te["precision"], "test_recall": e_te["recall"],
            "test_f1": e_te["f1"], "test_fpr": e_te["fpr"],
            "val_best_f1": best_f1_val, "decision_threshold": thr,
            "test_pr_auc_baseline": pos_rate["pos_rate_test"],
        })
        mlflow.set_tags({
            "task": "anomaly_warning", "model_family": "xgboost",
            "status": "candidate", "eval_reference": "proxy_window_labels",
        })
        mlflow.sklearn.log_model(
        clf,
        name="model",
        input_example=X_tr[:5],
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        print(f"[mlflow] run_id={run.info.run_id}")

        results["XGBoost"] = {"pr_auc_val": m_va["pr_auc"], "roc_auc_val": m_va["roc_auc"],
                              "pr_auc_test": m_te["pr_auc"], "roc_auc_test": m_te["roc_auc"],
                              "threshold": thr, "val_best_f1": best_f1_val,
                              **{f"test_{k}": v for k, v in e_te.items()}}

    # ======================= Comparaison finale ===========================
    print("\n===== COMPARAISON DES 2 CANDIDATS =====")
    print(f"  {'métrique':<18}{'LogReg':>10}{'XGBoost':>10}")
    rows = [("PR-AUC (val)", "pr_auc_val"), ("PR-AUC (test)", "pr_auc_test"),
            ("ROC-AUC (val)", "roc_auc_val"), ("ROC-AUC (test)", "roc_auc_test"),
            ("precision (test)", "test_precision"), ("recall (test)", "test_recall"),
            ("F1 (test)", "test_f1"), ("FPR (test)", "test_fpr"),
            ("seuil (choisi sur val)", "threshold")]
    for label, k in rows:
        print(f"  {label:<18}{results['LogReg'][k]:>10.4f}{results['XGBoost'][k]:>10.4f}")
    print(f"\n  PR-AUC baseline (taux de y=1 sur test) = {pos_rate['pos_rate_test']:.4f} "
          "-> un bon modèle doit dépasser nettement cette ligne de base.")


if __name__ == "__main__":
    main()