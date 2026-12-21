"""Central configuration shared across the ML pipeline.

Feature column definitions live in ``ml.features.feature_engineering``
(``MODEL_FEATURES``) and are intentionally not duplicated here. Database
access uses the ``DATABASE_URL`` environment variable (required, no
defaults) — see the loaders in ``ml.data`` and the per-task packages.
"""
import os
from pathlib import Path

# ---------- Direction task ----------
HORIZON_MIN = 15         # minutes ahead the direction target predicts
DEADBAND_PCT = 0.001     # dead band ±0.10% -> SIDEWAYS
DIRECTION_CLASSES = ["DOWN", "SIDEWAYS", "UP"]   # class indices 0, 1, 2

# ---------- Chronological split (time-ordered, never random) ----------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# the remainder is TEST, used exactly once for final metrics

RANDOM_STATE = 42

# ---------- Shared resources ----------
# Directory holding the versioned SQL contracts used by the data loaders.
SQL_DIRECTORY = Path(
    os.getenv("SQL_DIRECTORY", Path(__file__).resolve().parents[1] / "database")
)
