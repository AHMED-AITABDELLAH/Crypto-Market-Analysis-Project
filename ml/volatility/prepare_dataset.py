"""
Tâche 3 — Dataset de VOLATILITÉ.

CIBLE (calculée par nous, jamais lue depuis la table — les realized_vol_*
de la table sont des valeurs PASSÉES, donc des features) :
    rv_future(t) = sqrt( (1/H) * moyenne des r(t+i)², i=1..H ), r = return_1m
    y(t) = log(rv_future + eps)     <- exigence du projet (asymétrie)

Astuce pandas : rolling(H) regarde en ARRIÈRE ; calculée au temps t+H elle
couvre exactement t+1..t+H -> shift(-H) la ramène au temps t.

ANTI-FUITE : la cible de t regarde H minutes dans le futur -> purge de H
lignes aux frontières (identique à la direction).
"""
import numpy as np
import pandas as pd

from ml.config import VOL_HORIZON_MIN, EPS_LOG
from ml.data.prepare_data import split_chronological
from ml.features.feature_pipeline import build_X

HAR_FEATURES = ["realized_vol_5m", "realized_vol_15m", "realized_vol_60m"]


def make_vol_target(df: pd.DataFrame) -> pd.Series:
    """Volatilité réalisée FUTURE sur H minutes -> log. Les H dernières
    lignes n'ont pas de futur connu -> NaN -> supprimées ensuite."""
    mean_sq_future = (
        df["return_1m"].pow(2)
        .rolling(VOL_HORIZON_MIN, min_periods=VOL_HORIZON_MIN)
        .mean()
        .shift(-VOL_HORIZON_MIN)
    )
    return np.log(np.sqrt(mean_sq_future) + EPS_LOG)


def make_volatility_dataset(df: pd.DataFrame) -> dict:
    data = df.assign(target=make_vol_target(df))
    data = data[data["target"].notna()].reset_index(drop=True)

    train, val, test = split_chronological(data, purge=VOL_HORIZON_MIN)

    return {
        "X_train": build_X(train), "y_train": train["target"],
        "X_val":   build_X(val),   "y_val":   val["target"],
        "X_test":  build_X(test),  "y_test":  test["target"],
        # RV brutes (exp inverse du log) -> nécessaires pour QLIKE
        "rv_train": np.exp(train["target"]),
        "rv_val":   np.exp(val["target"]),
        "rv_test":  np.exp(test["target"]),
    }