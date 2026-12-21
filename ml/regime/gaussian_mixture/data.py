"""Prepare the shared Gold feature rows for Gaussian Mixture clustering."""
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.training.regime_data import make_regime_dataset

def prepare_regime_data():
    """Load, clean, and split the common feature set for regime candidates."""
    return make_regime_dataset(clean_dataset(load_market_features()))
