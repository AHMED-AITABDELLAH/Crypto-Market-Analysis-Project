"""Smoke tests for the Gaussian Mixture model factory."""
from ml.regime.gaussian_mixture.train import make_gmm

def test_gmm_factory_uses_requested_component_count():
    assert make_gmm(3).n_components == 3
