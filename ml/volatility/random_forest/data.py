"""Build the gap-aware future-volatility dataset and chronological partitions."""
from ml.training.volatility_data import load_volatility_training_frames
from ml.targets.volatility import build_volatility_dataset, chronological_split

def prepare_volatility_split(symbols=None):
    """Load Gold features and Silver closes, then label and purge split gaps."""
    features, candles = load_volatility_training_frames(symbols)
    return chronological_split(build_volatility_dataset(features, candles))
