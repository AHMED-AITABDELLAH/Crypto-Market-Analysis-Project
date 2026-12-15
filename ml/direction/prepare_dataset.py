"""
Tâche 1 — Construction du dataset de DIRECTION.

DÉFINITION DU LABEL (horizon H=15 min, deadband d=±0.10%) :
    r_future(t) = close(t + H) / close(t) - 1        <- le FUTUR, jamais le passé
    label(t)    = DOWN     si r_future <= -d
                  SIDEWAYS si -d < r_future < +d
                  UP       si r_future >= +d

ANTI-FUITE (3 barrières) :
    1. Le label utilise close(t+15) -> les 15 dernières lignes du dataset
       n'ont pas de futur connu -> label NaN -> supprimées.
    2. Split chronologique + purge de H lignes aux frontières (voir
       prepare_data.py) : aucune fenêtre de label de train ne chevauche val/test.
    3. Le StandardScaler sera fit UNIQUEMENT sur train (fait dans le script LR).
"""
import numpy as np
import pandas as pd

from ml.config import HORIZON_MIN, DEADBAND_PCT, DIRECTION_CLASSES
from ml.data.prepare_data import split_chronological
from ml.features.feature_pipeline import build_X

CLASS_TO_INT = {name: i for i, name in enumerate(DIRECTION_CLASSES)}


def make_labels(df: pd.DataFrame) -> pd.Series:
    """Label 3 classes à partir du prix FUTUR (shift négatif = futur en pandas)."""
    future_close = df["close_price"].shift(-HORIZON_MIN)
    r_future = future_close / df["close_price"] - 1.0

    label = pd.Series(np.nan, index=df.index, dtype="object")
    label[r_future <= -DEADBAND_PCT] = "DOWN"
    label[r_future >=  DEADBAND_PCT] = "UP"
    label[r_future.abs() < DEADBAND_PCT] = "SIDEWAYS"
    return label   # les H dernières lignes restent NaN (futur inconnu)


def make_direction_dataset(df: pd.DataFrame) -> dict:
    """Retourne les splits X/y prêts pour l'entraînement + métadonnées."""
    data = df.assign(label_str=make_labels(df))
    data = data[data["label_str"].notna()].reset_index(drop=True)  # barrière 1
    data["label"] = data["label_str"].map(CLASS_TO_INT).astype(int)

    train, val, test = split_chronological(data, purge=HORIZON_MIN)  # barrière 2

    print("[labels] distribution :")
    for name, i in CLASS_TO_INT.items():
        for s in ("train", "val", "test"):
            counts = data.loc[data["open_time"].isin(
                {"train": train, "val": val, "test": test}[s]["open_time"]), "label"]
            print(f"  {s:5s} {name:9s}: {(counts == i).mean():.1%}")

    return {
        "X_train": build_X(train), "y_train": train["label"],
        "X_val":   build_X(val),   "y_val":   val["label"],
        "X_test":  build_X(test),  "y_test":  test["label"],
        "test_times": test["open_time"],
    }