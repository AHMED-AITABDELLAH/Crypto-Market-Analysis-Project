"""Build smoothed datasets shared by K-Means and Gaussian Mixture."""

import pandas as pd

from ml.data.prepare_data import split_chronological

REGIME_FEATURES = ["regime_return", "regime_vol", "regime_momentum", "regime_volume"]
SMOOTH_WINDOW = 120


def build_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)
    for _, positions in df.groupby("symbol", sort=False).groups.items():
        group = df.loc[positions]
        result.loc[positions, "regime_return"] = group["return_1m"].rolling(SMOOTH_WINDOW).mean()
        result.loc[positions, "regime_vol"] = group["realized_vol_60m"]
        result.loc[positions, "regime_momentum"] = group["EMA_9_to_EMA_21"].rolling(SMOOTH_WINDOW).mean()
        result.loc[positions, "regime_volume"] = group["volume_zscore"].rolling(SMOOTH_WINDOW).mean()
    return result


def make_regime_dataset(df: pd.DataFrame) -> dict:
    feats = build_regime_features(df)
    data = pd.concat([df[["symbol", "open_time"]], feats], axis=1).dropna().reset_index(drop=True)
    train, val, test = split_chronological(data, purge=0)
    return {
        "X_train": train[REGIME_FEATURES], "X_val": val[REGIME_FEATURES],
        "X_test": test[REGIME_FEATURES], "times_train": train["open_time"],
        "times_val": val["open_time"], "times_test": test["open_time"],
    }
