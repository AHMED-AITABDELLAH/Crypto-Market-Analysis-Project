"""Guard the single feature-name contract shared by training and serving."""

from ml.features.feature_engineering import MODEL_FEATURES

# The Gold table stores these snake_case columns; the CamelCase MODEL_FEATURES
# names map onto them one-to-one via lower(). If a feature is added, removed,
# or renamed, this list must be updated together with the Gold schema.
GOLD_SNAKE_CASE_COLUMNS = [
    "return_1m", "return_5m", "return_15m", "return_60m",
    "price_to_sma_20", "ema_9_to_ema_21", "rsi_14",
    "macd_pct", "macd_signal_pct",
    "realized_vol_5m", "realized_vol_15m", "realized_vol_60m",
    "atr_14_pct", "volume_change", "volume_zscore",
    "high_low_range", "body_size", "candle_dir", "upper_wick", "lower_wick",
    "bollinger_width", "bollinger_position",
]


def test_model_features_map_one_to_one_onto_gold_columns():
    assert [name.lower() for name in MODEL_FEATURES] == GOLD_SNAKE_CASE_COLUMNS


def test_model_features_names_are_unique():
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))


def test_load_market_features_selects_every_model_feature():
    from ml.data.load_data import _FEATURE_SELECT

    select_names = {
        part.strip().split(" AS ")[-1].strip('"')
        for part in _FEATURE_SELECT.split(",")
    }
    assert select_names == set(MODEL_FEATURES)
