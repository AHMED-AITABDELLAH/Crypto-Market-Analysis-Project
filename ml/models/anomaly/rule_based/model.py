"""Past-only configurable volume and price-movement anomaly rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RULE_MODEL_NAME = "rule_based_market_anomaly"
RULE_MODEL_VERSION = "v1"


@dataclass(frozen=True)
class RuleConfig:
    lookback_candles: int = 60
    min_history_candles: int = 20
    high_volume_ratio: float = 3.0
    low_volume_ratio: float = 0.25
    price_move_z_threshold: float = 4.0
    minimum_price_move: float = 0.001
    model_version: str = RULE_MODEL_VERSION

    def __post_init__(self) -> None:
        if self.lookback_candles < 2 or not 2 <= self.min_history_candles <= self.lookback_candles:
            raise ValueError("rolling window must be >= min_history_candles >= 2")
        if self.high_volume_ratio <= 1 or not 0 < self.low_volume_ratio < 1:
            raise ValueError("volume ratio thresholds must straddle 1")
        if self.price_move_z_threshold <= 0 or self.minimum_price_move < 0:
            raise ValueError("price movement thresholds must be non-negative")
        if not self.model_version.strip():
            raise ValueError("model_version must be a non-empty stable identifier")


def score_rule_anomalies(features: pd.DataFrame, config: RuleConfig = RuleConfig()) -> pd.DataFrame:
    """Return only anomaly rows; all rolling references exclude the current row.

    The common anomaly score is the largest normalized rule severity, so
    higher values always mean more anomalous. Calculations restart at each
    feature segment and never use future candles.
    """
    required = {
        "symbol", "interval", "open_time", "feature_set_version", "segment_id",
        "volume", "return_1m",
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"features missing rule inputs: {', '.join(sorted(missing))}")
    frame = features.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    for column in ("volume", "return_1m"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values(["symbol", "open_time"], kind="mergesort").reset_index(drop=True)
    outputs: list[dict] = []

    for _, segment in frame.groupby(["symbol", "segment_id"], sort=False, dropna=False):
        segment = segment.copy()
        volumes = segment["volume"]
        returns = segment["return_1m"]
        volume_reference = volumes.shift(1).rolling(
            config.lookback_candles, min_periods=config.min_history_candles
        ).median()
        return_std = returns.shift(1).rolling(
            config.lookback_candles, min_periods=config.min_history_candles
        ).std(ddof=1)
        ratio = volumes / volume_reference.where(volume_reference > 0)
        valid_volume = ratio.notna() & np.isfinite(ratio)
        high_volume = valid_volume & ratio.ge(config.high_volume_ratio)
        low_volume = valid_volume & (ratio.le(config.low_volume_ratio) | (volumes.eq(0) & volume_reference.gt(0)))
        volume_severity = pd.Series(0.0, index=segment.index)
        volume_severity.loc[high_volume] = ratio.loc[high_volume] / config.high_volume_ratio
        safe_ratio = ratio.where(ratio > 0)
        volume_severity.loc[low_volume] = (
            config.low_volume_ratio / safe_ratio.loc[low_volume].replace(0, np.nan)
        ).fillna(config.low_volume_ratio * 4)

        standard_deviation_floor = max(
            config.minimum_price_move / config.price_move_z_threshold,
            np.finfo(float).eps,
        )
        reference_std = return_std.clip(lower=standard_deviation_floor)
        move_z = returns.abs() / reference_std
        price_trigger = (
            return_std.notna()
            & returns.abs().ge(config.minimum_price_move)
            & move_z.ge(config.price_move_z_threshold)
        )
        reasons: list[str] = []
        row_scores: list[float] = []
        anomaly_mask = high_volume | low_volume | price_trigger
        for idx in segment.index[anomaly_mask]:
            row_reasons = []
            candidates = [1.0]
            if high_volume.loc[idx]:
                row_reasons.append(f"high_volume_ratio={ratio.loc[idx]:.3f}")
                candidates.append(float(volume_severity.loc[idx]))
            if low_volume.loc[idx]:
                row_reasons.append(f"low_volume_ratio={ratio.loc[idx]:.3f}")
                candidates.append(float(volume_severity.loc[idx]))
            if price_trigger.loc[idx]:
                row_reasons.append(f"sudden_return_z={move_z.loc[idx]:.3f}")
                candidates.append(float(move_z.loc[idx] / config.price_move_z_threshold))
            reasons.append(";".join(row_reasons))
            row_scores.append(max(candidates))

        if not anomaly_mask.any():
            continue
        anomalous = segment.loc[anomaly_mask].copy()
        anomalous["anomaly_score"] = row_scores
        anomalous["reason"] = reasons
        anomalous["model_name"] = RULE_MODEL_NAME
        anomalous["model_version"] = config.model_version
        outputs.append(anomalous)

    if not outputs:
        return pd.DataFrame(
            columns=[*frame.columns, "anomaly_score", "reason", "model_name", "model_version"]
        )
    return pd.concat(outputs, ignore_index=True).sort_values(
        ["symbol", "open_time"], kind="mergesort"
    ).reset_index(drop=True)
