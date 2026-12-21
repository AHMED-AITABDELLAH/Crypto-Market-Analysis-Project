"""Smoke tests for the K-Means model factory."""
from ml.regime.kmeans.train import make_kmeans

def test_kmeans_factory_uses_requested_cluster_count():
    assert make_kmeans(3).n_clusters == 3
