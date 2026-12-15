"""
ml/anomaly/prepare_dataset.py
=============================
Construction du dataset NON SUPERVISÉ pour Isolation Forest (détection d'anomalies).

Méthodologie (rappel)
---------------------
1. Isolation Forest est non supervisé : pas de "y" d'entraînement. Le modèle
   apprend la structure des minutes NORMALES du marché sur TRAIN uniquement.
2. La colonne "proxy" est un pseudo-label construit par règles :
       |return_1m|    > quantile(q=0.995) de |return_1m| sur TRAIN
       high_low_range > quantile(q=0.995) de high_low_range sur TRAIN
       volume_zscore  > 4.0 (seuil fixe)
   Elle sert UNIQUEMENT à l'évaluation (Voie B : PR-AUC, F1, precision...).
   Elle n'entre JAMAIS dans l'entraînement et n'est PAS une vérité terrain.
3. Anti-fuite : seuils calés sur TRAIN, puis appliqués à val/test tels quels.
4. Split chronologique 70/15/15 : 70% train, puis les 30% restants coupés
   en deux moitiés (val / test).

CORRECTIF (KeyError: 'proxy')
-----------------------------
L'ancienne version découpait train/val/test AVANT d'ajouter la colonne "proxy".
En pandas, une slice créée avant l'ajout d'une colonne ne la voit jamais :
d["proxy"] levait KeyError. Nouvel ordre obligatoire :
    nettoyage NaN/inf -> seuils (sur train) -> colonne proxy sur TOUT le df
    -> split chronologique -> pack (X, proxy, times)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import FEATURE_COLUMNS, TRAIN_RATIO

# ---------------------------------------------------------------------------
# 1. Constantes du proxy (Voie B)
# ---------------------------------------------------------------------------
# Quantile calé sur TRAIN pour |return_1m| et high_low_range : ~0.5% des minutes
# train dépassent chaque seuil. L'union des 3 conditions donne ~1% de proxy+.
PROXY_RET_Q = 0.995
# Seuil FIXE sur volume_zscore (z-score déjà normalisé : 4 écarts-types).
PROXY_VOL_Z = 4.0

# Features d'entrée d'Isolation Forest : on réutilise la liste stationnaire
# unique du projet (config.FEATURE_COLUMNS) — une seule source de vérité.
# Aucune colonne en unités de prix brute (open/close/sma/ema/atr/volume...).
# La colonne "proxy" n'y est PAS : elle est créée après, et ne doit jamais
# entrer dans X (sinon on entraînerait sur le pseudo-label = fuite !).
ANOMALY_FEATURES: list[str] = list(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 2. Construction de X
# ---------------------------------------------------------------------------
def build_X(d: pd.DataFrame) -> np.ndarray:
    """Matrice (n_samples, n_features) pour Isolation Forest.

    - Sélection des colonnes ANOMALY_FEATURES
    - Cast explicite en float64 (sklearn l'exige)
    - Le nettoyage NaN/inf a déjà été fait en amont sur le df complet ;
      le test ci-dessous est un garde-fou (échoue vite, message clair).
    """
    X_arr = d[ANOMALY_FEATURES].astype(np.float64).to_numpy(dtype=np.float64)
    if not np.isfinite(X_arr).all():
        n_bad = int((~np.isfinite(X_arr).all(axis=1)).sum())
        raise ValueError(
            f"{n_bad} lignes contiennent encore NaN/inf dans X : "
            "le nettoyage amont a échoué — ne contourne pas, corrige l'amont."
        )
    return X_arr


# ---------------------------------------------------------------------------
# 3. Dataset complet
# ---------------------------------------------------------------------------
def make_anomaly_dataset_unsupervised(df: pd.DataFrame) -> dict:
    """Découpe chronologique + pseudo-labels proxy + matrices X.

    Paramètre
    ---------
    df : DataFrame chargé via load_market_features() (déjà trié par open_time,
         filtré sur feature_ready = TRUE).

    Retour
    ------
    {"train": {...}, "val": {...}, "test": {...}}
    avec, pour chaque split :
        X      : ndarray (n, d)        -> entrée Isolation Forest
        proxy  : ndarray int8 (n,)     -> pseudo-labels, évaluation SEULEMENT
        times  : Series datetime (n,)  -> open_time, pour alertes / écriture BDD
    """
    df = df.copy().reset_index(drop=True)

    # --- Étape 0 : nettoyage NaN/inf sur les features --------------------
    # Isolation Forest ne tolère NI NaN NI inf. On retire ces lignes AVANT
    # le split pour conserver des splits contigus dans le temps.
    X_check = df[ANOMALY_FEATURES].to_numpy(dtype=np.float64)
    mask_ok = np.isfinite(X_check).all(axis=1)
    n_drop = int((~mask_ok).sum())
    if n_drop > 0:
        print(f"[clean] {n_drop} lignes supprimées (NaN/inf dans les features)")
        df = df.loc[mask_ok].copy().reset_index(drop=True)

    n = len(df)
    if n == 0:
        raise ValueError(
            "Aucune ligne restante après nettoyage : vérifie ANOMALY_FEATURES "
            "et le contenu de gold.market_features."
        )

    n_train = int(n * TRAIN_RATIO)   # 70%
    n_rest = n - n_train
    n_val = n_rest // 2              # 15% (moitié des 30% restants)
    n_test = n_rest - n_val          # 15%

    # --- Étape 1 : affichage du split (dates, avant découpe réelle) ------
    print(f"[split] train={n_train:,}  val={n_val:,}  test={n_test:,}")
    print(f"        train: {df['open_time'].iloc[0]} -> {df['open_time'].iloc[n_train - 1]}")
    print(f"        test : {df['open_time'].iloc[n_train + n_val]} -> {df['open_time'].iloc[n - 1]}")

    # --- Étape 2 : seuils du proxy calés sur TRAIN uniquement ------------
    sub_tr = df.iloc[:n_train]
    thr_ret = float(sub_tr["return_1m"].abs().quantile(PROXY_RET_Q))
    thr_rng = float(sub_tr["high_low_range"].quantile(PROXY_RET_Q))
    thr_volz = float(PROXY_VOL_Z)
    print(f"[proxy] seuils calés sur TRAIN: |ret_1m|>{thr_ret:.5f}, range>{thr_rng:.5f}, vol_z>{thr_volz}")

    # --- Étape 3 : colonne proxy sur TOUT le df, AVANT le découpage ------
    # Les MÊMES seuils (issus de train) sont appliqués à val et test :
    # c'est exactement ce qui empêche toute fuite d'information.
    df["proxy"] = (
        (df["return_1m"].abs() > thr_ret)
        | (df["high_low_range"] > thr_rng)
        | (df["volume_zscore"] > thr_volz)
    ).astype(np.int8)

    # --- Étape 4 : split chronologique (la colonne proxy existe déjà) ----
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train + n_val].copy()
    test = df.iloc[n_train + n_val:].copy()

    # --- Étape 5 : taux de proxy par split (simple contrôle) -------------
    print(
        f"[proxy] taux : train={train['proxy'].mean():.3%}, "
        f"val={val['proxy'].mean():.3%}, test={test['proxy'].mean():.3%}"
    )

    return {"train": _pack(train), "val": _pack(val), "test": _pack(test)}


def _pack(d: pd.DataFrame) -> dict:
    """Prépare le dictionnaire final d'un split : X, proxy, times.

    - proxy en ndarray : directement utilisable par sklearn (precision_score...)
    - times réindexé 0..n-1 : évite tout désalignement si le script
      d'entraînement reconstruit un DataFrame à partir de plusieurs Series
      (sans reset_index, l'index global de test commencerait à ~419 000 et
      un pd.concat produirait des NaN partout).
    """
    return {
        "X": build_X(d),
        "proxy": d["proxy"].to_numpy(dtype=np.int8),
        "times": d["open_time"].reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# 4. Auto-test rapide : python -m ml.anomaly.prepare_dataset
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ml.data.load_data import load_market_features

    df = load_market_features()
    ds = make_anomaly_dataset_unsupervised(df)
    for name, sp in ds.items():
        print(
            f"{name:>5} | X={sp['X'].shape} | "
            f"proxy+ = {int(sp['proxy'].sum()):,} ({sp['proxy'].mean():.3%})"
        )