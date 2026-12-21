"""Prepare the shared Gold feature rows for direction candidates."""
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.training.direction_data import make_direction_dataset

def prepare_direction_data():
    """Load, clean, label, and split rows using the shared direction contract."""
    return make_direction_dataset(clean_dataset(load_market_features()))
