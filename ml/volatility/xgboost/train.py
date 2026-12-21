"""Train the XGBoost volatility candidate through the shared split contract."""
import os
from .data import prepare_volatility_split
from .trainer import train_volatility_regressor

def main():
    """Load Gold/Silver data, build gap-aware labels, and log a training run."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required for volatility training")
    split = prepare_volatility_split(["BTCUSDT"])
    return train_volatility_regressor(split, tracking_uri=tracking_uri)
