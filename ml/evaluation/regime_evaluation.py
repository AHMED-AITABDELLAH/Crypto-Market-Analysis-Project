"""Clustering metrics and interpretation for regime models."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from ml.config import RANDOM_STATE

SAMPLE_SIZE = 20000


def clustering_metrics(X, labels, sample_size: int = SAMPLE_SIZE) -> dict:
    """Calculate clustering metrics on a deterministic sample when needed."""
    X = np.asarray(X)
    labels = np.asarray(labels)
    if len(X) > sample_size:
        indices = np.random.RandomState(RANDOM_STATE).choice(
            len(X), sample_size, replace=False
        )
        X, labels = X[indices], labels[indices]
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def stability_ari(make_model, X_train, k) -> float:
    """Compare cluster assignments from two disjoint train subsets."""
    half = len(X_train) // 2
    first = make_model(k).fit(X_train[:half])
    second = make_model(k).fit(X_train[half:])
    return float(adjusted_rand_score(first.predict(X_train), second.predict(X_train)))


def cluster_profile(X_raw: pd.DataFrame, labels) -> pd.DataFrame:
    """Summarize original, unscaled features for each cluster."""
    frame = X_raw.assign(cluster=labels)
    profile = frame.groupby("cluster").mean()
    profile["n"] = frame.groupby("cluster").size()
    return profile


def name_clusters(profile: pd.DataFrame) -> dict:
    """Assign transparent bull/bear and high/low volatility names."""
    median_return = profile["regime_return"].median()
    median_volatility = profile["regime_vol"].median()
    return {
        cluster: ("bull" if row["regime_return"] >= median_return else "bear")
        + ("_highvol" if row["regime_vol"] >= median_volatility else "_lowvol")
        for cluster, row in profile.iterrows()
    }


def reference_labels(X_raw: pd.DataFrame) -> np.ndarray:
    """Create rule-derived reference labels for descriptive coherence only."""
    median_volatility = X_raw["regime_vol"].median()
    return (
        (X_raw["regime_return"] > 0).astype(int) * 2
        + (X_raw["regime_vol"] > median_volatility).astype(int)
    ).values


def coherence_ari(labels_clusters, labels_reference) -> float:
    return float(adjusted_rand_score(labels_reference, labels_clusters))


__all__ = [
    "clustering_metrics", "stability_ari", "cluster_profile", "name_clusters",
    "reference_labels", "coherence_ari",
]
