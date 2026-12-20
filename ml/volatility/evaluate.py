"""
Métriques FINALES de volatilité — plan du projet :
    PRINCIPALES : RMSE(log), MAE(log), QLIKE (échelle variance)
    SECONDAIRES : R² (log)
    EXCLUE      : MAPE — cible proche de 0 -> division explosive (interdit).

QLIKE = mean( v/v̂ - ln(v/v̂) - 1 ), v = RV²réelle, v̂ = exp(2·ŷ).
Pénalise la SOUS-estimation du risque plus fort que la surestimation.
Floor de v̂ à eps : sans lui, une prédiction ~0 donne un QLIKE infini.
"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

EPS = 1e-12


def evaluate_regressor(y_true_log, y_pred_log, rv_true) -> dict:
    y_pred_log = np.asarray(y_pred_log)
    y_true_log = np.asarray(y_true_log)

    # QLIKE sur l'échelle VARIANCE (volatilité²)
    v_true = np.asarray(rv_true, dtype=float) ** 2
    v_pred = np.clip(np.exp(2.0 * y_pred_log), EPS, None)
    ratio = v_true / v_pred
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

    return {
        "rmse_log": float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
        "mae_log":  float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log":   float(r2_score(y_true_log, y_pred_log)),
        "qlike":    qlike,
    }


def print_final_report(m: dict) -> None:
    print("\n========= MÉTRIQUES FINALES VOLATILITÉ (TEST) =========")
    print("  (MAPE volontairement exclue : cible proche de 0)")
    for k, v in m.items():
        print(f"  {k:10s}: {v:.6f}")