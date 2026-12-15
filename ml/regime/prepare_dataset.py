"""
Tâche 4 — Dataset de RÉGIMES : variables LISSÉES (exigence du projet,
fenêtre 120 min >= 60). Les 120 premières lignes (warmup) sont supprimées.
Split chronologique, purge=0 (aucune cible future : le clustering décrit
le présent). Fit du scaler et des modèles sur TRAIN uniquement.
"""
import pandas as pd

from ml.data.prepare_data import split_chronological

REGIME_FEATURES = ["regime_return", "regime_vol", "regime_momentum", "regime_volume"]
SMOOTH_WINDOW = 120


def build_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=df.index)
    r["regime_return"]   = df["return_1m"].rolling(SMOOTH_WINDOW).mean()   # direction lissée
    r["regime_vol"]      = df["realized_vol_60m"]                          # risque (déjà 60 min)
    r["regime_momentum"] = df["ema_9_to_ema_21"].rolling(SMOOTH_WINDOW).mean()
    r["regime_volume"]   = df["volume_zscore"].rolling(SMOOTH_WINDOW).mean()
    return r


def make_regime_dataset(df: pd.DataFrame) -> dict:
    feats = build_regime_features(df)
    data = pd.concat([df[["open_time"]], feats], axis=1).dropna().reset_index(drop=True)
    train, val, test = split_chronological(data, purge=0)
    cols = lambda d: d[REGIME_FEATURES]
    return {"X_train": cols(train), "X_val": cols(val), "X_test": cols(test),
            "times_train": train["open_time"], "times_val": val["open_time"],
            "times_test": test["open_time"]}