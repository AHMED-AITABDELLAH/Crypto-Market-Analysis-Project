"""Compatibility entry point for Gold feature generation.

The implementation is owned by ``ml.features.generate_features``; this module
keeps the existing ``scripts.feature_generation`` imports working.
"""

from ml.features.generate_features import (
    FEATURE_LOOKBACK_CANDLES,
    FEATURE_SET_VERSION,
    LEVEL_COLUMNS,
    MODEL_FEATURES,
    SQL_DIRECTORY,
    TARGET_CHUNK_SIZE,
    build_features,
    connect_to_project_database,
    generate_historical_features,
    generate_realtime_features,
    read_required_sql,
)

__all__ = [
    "FEATURE_LOOKBACK_CANDLES", "FEATURE_SET_VERSION", "LEVEL_COLUMNS", "MODEL_FEATURES",
    "SQL_DIRECTORY", "TARGET_CHUNK_SIZE", "build_features", "connect_to_project_database",
    "generate_historical_features", "generate_realtime_features", "read_required_sql",
]
