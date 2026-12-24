"""Clustering metrics and cluster descriptions for regime candidates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score

from ml.models.regime.target import reference_labels

SILHOUETTE_SAMPLE_SIZE = 5000


def clustering_metrics(features, labels, *, random_state: int = 42) -> dict[str, float]:
    values = np.asarray(features, dtype=float)
    cluster_ids = np.asarray(labels)
    unique = np.unique(cluster_ids)
    if len(unique) < 2 or len(unique) >= len(cluster_ids):
        raise ValueError("clustering metrics require at least two non-singleton clusters")
    silhouette = silhouette_score(
        values,
        cluster_ids,
        sample_size=min(SILHOUETTE_SAMPLE_SIZE, len(values)),
        random_state=random_state,
    )
    return {
        "silhouette": float(silhouette),
        "davies_bouldin": float(davies_bouldin_score(values, cluster_ids)),
        "calinski_harabasz": float(calinski_harabasz_score(values, cluster_ids)),
    }


def stability_ari(make_model, train_features: np.ndarray) -> float:
    """Compare two models fitted on disjoint training halves using ARI."""
    half = len(train_features) // 2
    if half < 2:
        return 0.0
    first = make_model().fit(train_features[:half])
    second = make_model().fit(train_features[half:])
    return float(adjusted_rand_score(first.predict(train_features), second.predict(train_features)))


def cluster_profile(raw_features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    grouped = raw_features.assign(cluster=np.asarray(labels)).groupby("cluster")
    profile = grouped.mean(numeric_only=True)
    profile["n"] = grouped.size()
    return profile


def coherence_ari(raw_features: pd.DataFrame, labels: np.ndarray) -> float:
    """Return circular rule-label agreement for reference only, never accuracy."""
    return float(adjusted_rand_score(reference_labels(raw_features), np.asarray(labels)))
