"""
Évaluation des régimes — plan du projet :
    PRINCIPALES : Silhouette ([-1,1], + grand = mieux, sur ÉCHANTILLON 20k
                  car O(n²)), Davies-Bouldin (+ petit = mieux),
                  Calinski-Harabasz (+ grand = mieux),
                  STABILITÉ = ARI entre deux clustergings sur fenêtres
                  disjointes du train (> 0.5 = partition reproductible).
    COHÉRENCE   : ARI avec étiquettes de référence PAR RÈGLES — CIRCALES
                  (mêmes variables que le clustering) -> indicateur de
                  cohérence, JAMAIS une vérité terrain.
    NAMING      : d'après les MOYENNES (rendement, vol, momentum).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

from ml.config import RANDOM_STATE

SAMPLE_SIZE = 20000


def clustering_metrics(X, labels, sample_size: int = SAMPLE_SIZE) -> dict:
    """Silhouette sur échantillon fixe : 345k points = ~100 Go de distances."""
    X = np.asarray(X)
    labels = np.asarray(labels)
    if len(X) > sample_size:
        idx = np.random.RandomState(RANDOM_STATE).choice(len(X), sample_size, replace=False)
        X, labels = X[idx], labels[idx]
    return {
        "silhouette":         float(silhouette_score(X, labels)),
        "davies_bouldin":     float(davies_bouldin_score(X, labels)),
        "calinski_harabasz":  float(calinski_harabasz_score(X, labels)),
    }


def stability_ari(make_model, X_train, k) -> float:
    """Un modèle par moitié du train -> ARI entre les deux partitions
    prédites sur tout le train. ARI=1 : reproductible ; ~0 : aléatoire."""
    half = len(X_train) // 2
    m1 = make_model(k).fit(X_train[:half])
    m2 = make_model(k).fit(X_train[half:])
    return float(adjusted_rand_score(m1.predict(X_train), m2.predict(X_train)))


def cluster_profile(X_raw: pd.DataFrame, labels) -> pd.DataFrame:
    """Moyennes des features PAR cluster, sur valeurs NON scalées (lisibles)."""
    tmp = X_raw.assign(cluster=labels)
    prof = tmp.groupby("cluster").mean()
    prof["n"] = tmp.groupby("cluster").size()
    return prof


def name_clusters(profile: pd.DataFrame) -> dict:
    """Nommage transparent par les moyennes (jamais par numéro) :
    return >= médiane -> 'bull' sinon 'bear' ; vol >= médiane -> 'highvol'
    sinon 'lowvol'. Le tableau des profils reste la référence humaine."""
    med_ret = profile["regime_return"].median()
    med_vol = profile["regime_vol"].median()
    return {c: ("bull" if r["regime_return"] >= med_ret else "bear")
               + ("_highvol" if r["regime_vol"] >= med_vol else "_lowvol")
            for c, r in profile.iterrows()}


def reference_labels(X_raw: pd.DataFrame) -> np.ndarray:
    """Règles simples : bull/bear selon le signe du return lissé, fort/faible
    volume selon la médiane. CIRCULAIRE -> uniquement pour l'ARI de cohérence."""
    med_vol = X_raw["regime_vol"].median()
    return ((X_raw["regime_return"] > 0).astype(int) * 2
            + (X_raw["regime_vol"] > med_vol).astype(int)).values


def coherence_ari(labels_clusters, labels_reference) -> float:
    return float(adjusted_rand_score(labels_reference, labels_clusters))