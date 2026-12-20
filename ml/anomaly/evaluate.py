"""
ml/anomaly/evaluate.py
======================
Évaluation d'Isolation Forest — deux voies COMPLÉMENTAIRES :

  Voie A (principale) : diagnostics NON supervisés, sans aucun label.
      - taux d'alerte par split
      - alertes par jour (min / médiane / max)
      - top-K des minutes les plus anormales, avec contexte marché
        (return_1m, high_low_range, volume_zscore...) pour inspection MANUELLE.

  Voie B (secondaire) : métriques contre les pseudo-labels "proxy"
      (PR-AUC, ROC-AUC, precision, recall, F1, FPR).
      [ATTENTION] Les proxy ne sont PAS une vérité terrain : ils ne servent
      qu'à comparer objectivement plusieurs runs entre eux.

CORRECTIF (IndexError) : build_X() renvoie un ndarray (exigé par sklearn),
or l'ancienne version indexait X avec des noms de colonnes ("return_1m"),
ce qui n'est valide que sur un DataFrame. La fonction _as_dataframe()
reconstruit un DataFrame nommé à partir de ANOMALY_FEATURES — l'ordre des
colonnes de build_X() est exactement ANOMALY_FEATURES, donc la
reconstruction est fidèle.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.anomaly.prepare_dataset import ANOMALY_FEATURES


# ---------------------------------------------------------------------------
# 0. Utilitaire : ndarray -> DataFrame nommé
# ---------------------------------------------------------------------------
def _as_dataframe(X) -> pd.DataFrame:
    """Reconstruit un DataFrame nommé depuis le ndarray renvoyé par build_X().

    Contrat : les colonnes du ndarray sont dans l'ordre EXACT de
    ANOMALY_FEATURES (garanti par build_X, qui fait d[ANOMALY_FEATURES]).
    Si un jour tu changes l'ordre dans build_X, ce contrat casse ici :
    c'est volontaire, pour détecter l'incohérence tout de suite.
    """
    if isinstance(X, pd.DataFrame):
        return X
    X_arr = np.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(ANOMALY_FEATURES):
        raise ValueError(
            f"X a la forme {X_arr.shape}, incompatible avec "
            f"{len(ANOMALY_FEATURES)} features. Le ndarray doit venir de "
            "build_X() (ordre des colonnes = ANOMALY_FEATURES)."
        )
    return pd.DataFrame(X_arr, columns=ANOMALY_FEATURES)


# ---------------------------------------------------------------------------
# 1. Voie A — diagnostics non supervisés (pas de label)
# ---------------------------------------------------------------------------
def unsupervised_report(scores, thr, X=None, times=None, top_k=10, label="test") -> dict:
    """Diagnostics sans label : taux d'alerte, rythme journalier, top-K.

    Paramètres
    ----------
    scores : ndarray (n,)  -> -decision_function, PLUS GRAND = PLUS ANORMAL
    thr    : float         -> seuil calé sur TRAIN (quantile des scores train)
    X      : ndarray/DataFrame optionnel -> pour le contexte du top-K
    times  : Series datetime optionnelle  -> pour dater alertes et top-K
    """
    scores = np.asarray(scores, dtype=np.float64)
    alert = scores > thr
    n_alert = int(alert.sum())
    rate = float(n_alert / len(scores))

    print(f"===== VOIE A — DIAGNOSTICS NON SUPERVISÉS ({label}) =====")
    print(f"  minutes alertées : {n_alert:,} / {len(scores):,} ({rate:.3%})")

    out = {"alert_count": n_alert, "alert_rate": rate}
    t = pd.Series(times).reset_index(drop=True) if times is not None else None

    # --- Rythme des alertes par jour (seulement les jours AVEC alertes) ---
    if t is not None and n_alert > 0:
        per_day = t[alert].dt.date.value_counts()
        print(f"  alertes/jour : min={per_day.min()}, méd={per_day.median():.0f}, max={per_day.max()}")
        out["alerts_per_day_median"] = float(per_day.median())
        out["alerts_per_day_max"] = int(per_day.max())

    # --- Top-K des minutes les plus anormales + contexte marché -----------
    # Objectif : inspection MANUELLE. Une vraie anomalie doit se "voir"
    # dans les colonnes de contexte (grosse mèche, gros volume, gros retour).
    if X is not None:
        feats = _as_dataframe(X)
        ctx_cols = [c for c in (
            "return_1m", "high_low_range", "volume_zscore",
            "realized_vol_5m", "volume_change",
        ) if c in feats.columns]
        top_idx = np.argsort(scores)[::-1][:top_k]   # score décroissant
        data = {"score": scores[top_idx]}
        if t is not None:
            data["open_time"] = t.to_numpy()[top_idx]
        for c in ctx_cols:
            data[c] = feats[c].to_numpy()[top_idx]
        top = pd.DataFrame(data)
        num_cols = top.select_dtypes(include="number").columns
        top[num_cols] = top[num_cols].round(5)
        print(f"  top-{top_k} minutes les plus anormales (score décroissant) :")
        with pd.option_context("display.max_columns", None, "display.width", 160):
            print(top.to_string(index=False))

    return out


# ---------------------------------------------------------------------------
# 2. Voie B — métriques contre les pseudo-labels proxy
# ---------------------------------------------------------------------------
def proxy_metrics(scores, proxy, thr, label="test") -> dict:
    """Métriques vs proxy : PR-AUC, ROC-AUC, precision, recall, F1, FPR.

    y_pred = 1 si score > thr (LE MÊME seuil que la Voie A, calé sur TRAIN —
    jamais re-calé sur val/test, sinon fuite).
    [RAPPEL] le proxy est construit par règles : ces métriques mesurent la
    COHÉRENCE du modèle avec nos règles, pas une performance "réelle".
    """
    scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(proxy).astype(int)
    y_pred = (scores > thr).astype(int)

    print(f"===== VOIE B — MÉTRIQUES vs PROXY ({label}) =====")
    print("  [RAPPEL] proxy = pseudo-labels par règles, PAS une vérité terrain.")

    res = {
        "proxy_pr_auc": float(average_precision_score(y_true, scores)),
        "proxy_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "proxy_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "proxy_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_true.min() != y_true.max():   # ROC-AUC indéfini si une seule classe
        res["proxy_roc_auc"] = float(roc_auc_score(y_true, scores))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res["proxy_fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    print(
        f"  PR-AUC={res['proxy_pr_auc']:.4f} | "
        f"ROC-AUC={res.get('proxy_roc_auc', float('nan')):.4f}"
    )
    print(
        f"  precision={res['proxy_precision']:.4f} | recall={res['proxy_recall']:.4f} | "
        f"F1={res['proxy_f1']:.4f} | FPR={res['proxy_fpr']:.5f}"
    )
    print(f"  confusion (proxy) : TP={tp:,} FP={fp:,} FN={fn:,} TN={tn:,}")
    return res