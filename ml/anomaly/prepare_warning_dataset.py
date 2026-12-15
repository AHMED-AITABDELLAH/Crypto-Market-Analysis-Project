"""
ml/anomaly/prepare_warning_dataset.py
=====================================
Dataset pour la tâche EARLY WARNING : prédire si une anomalie (proxy)
se produira dans les 15 minutes qui suivent la minute courante.

Définition du label (maths) :
    y(t) = 1  si  max{ a(tau) : tau in (t, t+15] } = 1,  sinon 0
    où a(tau) = indicateur proxy de la minute tau (mêmes règles que
    prepare_dataset : |ret_1m| > q99.5(train), range > q99.5(train), vol_z > 4).

Deux points anti-fuite critiques :
  1. La fenêtre EXCLUT la minute courante t. Sinon y(t) contiendrait a(t),
     parfaitement déductible de X(t) -> le modèle apprendrait à recalculer
     le proxy au lieu de PRÉDIRE (PR-AUC ~ 1, résultat sans valeur).
  2. Purge = horizon : les labels regardent vers l'AVANT, donc seules les
     15 dernières lignes de train (resp. val) ont une fenêtre (t, t+15] qui
     traverse la frontière vers la période suivante -> supprimées.
     (Début de val/test : fenêtres entièrement internes -> pas de purge utile.)

Le reste est identique aux autres tâches : split chronologique 70/15/15,
features stationnaires ANOMALY_FEATURES, seuils proxy calés sur train.
"""

import numpy as np
import pandas as pd

from ml.config import TRAIN_RATIO
from ml.anomaly.prepare_dataset import (
    ANOMALY_FEATURES,
    PROXY_RET_Q,
    PROXY_VOL_Z,
    build_X,
)

WARNING_HORIZON = 15   # minutes : fenêtre du label, ET purge aux frontières


def make_anomaly_warning_dataset(df: pd.DataFrame) -> dict:
    """Découpe chronologique + labels early warning + matrices X.

    Retour : {"train"/"val"/"test": {"X", "y", "proxy_now", "times"}}
        X         : ndarray (n, d)   features de la minute t (regard PASSÉ seulement)
        y         : ndarray int8 (n) 1 si anomalie-proxy dans (t, t+15]
        proxy_now : ndarray int8 (n) indicateur proxy de t (diagnostic, PAS une feature)
        times     : Series datetime  open_time de t
    """
    df = df.copy().reset_index(drop=True)

    # --- Étape 0 : nettoyage NaN/inf (même logique que prepare_dataset) ---
    X_check = df[ANOMALY_FEATURES].to_numpy(dtype=np.float64)
    mask_ok = np.isfinite(X_check).all(axis=1)
    n_drop = int((~mask_ok).sum())
    if n_drop > 0:
        print(f"[clean] {n_drop} lignes supprimées (NaN/inf dans les features)")
        df = df.loc[mask_ok].copy().reset_index(drop=True)

    n = len(df)
    n_train0 = int(n * TRAIN_RATIO)

    # --- Étape 1 : seuils proxy calés sur TRAIN uniquement ----------------
    sub_tr = df.iloc[:n_train0]
    thr_ret = float(sub_tr["return_1m"].abs().quantile(PROXY_RET_Q))
    thr_rng = float(sub_tr["high_low_range"].quantile(PROXY_RET_Q))
    thr_volz = float(PROXY_VOL_Z)
    print(f"[proxy] seuils calés sur TRAIN: |ret_1m|>{thr_ret:.5f}, range>{thr_rng:.5f}, vol_z>{thr_volz}")

    df["proxy"] = (
        (df["return_1m"].abs() > thr_ret)
        | (df["high_low_range"] > thr_rng)
        | (df["volume_zscore"] > thr_volz)
    ).astype(np.int8)

    # --- Étape 2 : label y(t) = max a(tau) pour tau dans (t, t+15] --------
    # Astuce pandas : le rolling regarde vers le PASSÉ. En inversant la série,
    # le rolling-max devient un max VERS L'AVANT sur la série originale :
    #   a_fwd[t]   = a(t+1)          (shift(-1))
    #   y(t)       = max(a_fwd[t] ... a_fwd[t+14]) = max(a(t+1) ... a(t+15))
    # min_periods=15 -> les 15 dernières lignes (fenêtre incomplète) = NaN.
    a_fwd = df["proxy"].shift(-1)
    y = a_fwd[::-1].rolling(WARNING_HORIZON, min_periods=WARNING_HORIZON).max()[::-1]
    df["y"] = y

    df = df.dropna(subset=["y"]).reset_index(drop=True)
    df["y"] = df["y"].astype(np.int8)

    # --- Étape 3 : split chronologique + purge aux frontières -------------
    n2 = len(df)
    n_train = int(n2 * TRAIN_RATIO)
    n_rest = n2 - n_train
    n_val = n_rest // 2
    h = WARNING_HORIZON

    train = df.iloc[:n_train - h].copy()                    # purge : labels qui regardent dans val
    val = df.iloc[n_train: n_train + n_val - h].copy()      # purge : labels qui regardent dans test
    test = df.iloc[n_train + n_val:].copy()

    print(f"[split] train={len(train):,}  val={len(val):,}  test={len(test):,} "
          f"(purge={h} min en fin de train et de val)")
    print(f"        train: {train['open_time'].iloc[0]} -> {train['open_time'].iloc[-1]}")
    print(f"        test : {test['open_time'].iloc[0]} -> {test['open_time'].iloc[-1]}")

    print(f"[label] taux y=1 (anomalie dans les {h} min suivantes) : "
          f"train={train['y'].mean():.2%}, val={val['y'].mean():.2%}, test={test['y'].mean():.2%}")

    # --- Diagnostic de clustering (argument clé du rapport) ---------------
    # Si les anomalies sont groupées, P(y=1) juste après une anomalie >> P(y=1)
    # en temps normal : c'est LE signal que le modèle peut apprendre.
    for name, part in (("train", train), ("test", test)):
        p_all = part["y"].mean()
        m1 = part["proxy"] == 1
        p1 = part.loc[m1, "y"].mean() if m1.any() else float("nan")
        p0 = part.loc[~m1, "y"].mean() if (~m1).any() else float("nan")
        print(f"[diag] {name}: P(y=1) global={p_all:.2%} | si proxy(t)=1 : {p1:.2%} "
              f"| si proxy(t)=0 : {p0:.2%}")

    return {"train": _pack(train), "val": _pack(val), "test": _pack(test)}


def _pack(d: pd.DataFrame) -> dict:
    return {
        "X": build_X(d),
        "y": d["y"].to_numpy(dtype=np.int8),
        "proxy_now": d["proxy"].to_numpy(dtype=np.int8),
        "times": d["open_time"].reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# Auto-test rapide : python -m ml.anomaly.prepare_warning_dataset
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ml.data.load_data import load_market_features

    df = load_market_features()
    ds = make_anomaly_warning_dataset(df)
    for name, sp in ds.items():
        print(f"{name:>5} | X={sp['X'].shape} | y+ = {int(sp['y'].sum()):,} ({sp['y'].mean():.2%})")