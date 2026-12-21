"""Train the Random Forest volatility candidate through the same split."""
import os
from .data import prepare_volatility_split
from .trainer import train_random_forest_volatility

def main():
    """Load the shared training split and log the Random Forest candidate."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required for volatility training")
    split = prepare_volatility_split(["BTCUSDT"])
    return train_random_forest_volatility(split, tracking_uri=tracking_uri)
