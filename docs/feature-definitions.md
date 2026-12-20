# Shared Feature Definitions

**Feature set version:** `v1`<br>
**Input:** closed `silver.candles` rows for the `1m` interval. All rolling calculations are ordered by `symbol, open_time` and restart at each missing-minute gap.

Returns use close-to-close simple percentage changes. Rolling standard deviations use the sample standard deviation (`ddof=1`) and are not annualized. EMA uses `adjust=False`. Wilder smoothing is seeded with the first full window's arithmetic mean and then recursively updated with `alpha=1/period`. Windows include the current candle and use only current and earlier observations.

| Feature | Formula | Window | Notes |
|---|---|---:|---|
| `return_1m` | `close / close.shift(1) - 1` | 1 min | Simple close-to-close return. |
| `return_5m` | `close / close.shift(5) - 1` | 5 min | Past-only. |
| `return_15m` | `close / close.shift(15) - 1` | 15 min | Past-only. |
| `return_60m` | `close / close.shift(60) - 1` | 60 min | Past-only. |
| `SMA_5` | Rolling arithmetic mean of close | 5 candles | Price-level reference column. |
| `SMA_20` | Rolling arithmetic mean of close | 20 candles | Price-level reference column. |
| `EMA_9` | Span-9 exponential mean of close | 9-period EMA | Price-level reference column; `adjust=False`. |
| `EMA_21` | Span-21 exponential mean of close | 21-period EMA | Price-level reference column; `adjust=False`. |
| `price_to_SMA_20` | `close / SMA_20 - 1` | 20 candles | Scale-free relative deviation. |
| `EMA_9_to_EMA_21` | `EMA_9 / EMA_21 - 1` | 9/21 EMA | Scale-free relative spread. |
| `RSI_14` | `100 - 100 / (1 + avg_gain / avg_loss)` | 14 changes | Wilder averages (`alpha=1/14`); flat prices yield 50, zero losses yield 100, zero gains yield 0. |
| `MACD` | `EMA_12(close) - EMA_26(close)` | 12/26 EMA | Price-level reference column. |
| `MACD_signal` | `EMA_9(MACD)` | 9 MACD values | Price-level reference column. |
| `MACD_pct` | `MACD / close` | MACD windows | Scale-free MACD. |
| `MACD_signal_pct` | `MACD_signal / close` | MACD windows | Scale-free signal. |
| `realized_vol_5m` | Rolling sample std. dev. of `return_1m` | 5 returns | Not annualized. |
| `realized_vol_15m` | Rolling sample std. dev. of `return_1m` | 15 returns | Not annualized. |
| `realized_vol_60m` | Rolling sample std. dev. of `return_1m` | 60 returns | Not annualized. |
| `ATR_14` | Wilder-smoothed true range | 14 candles | True range is max of `high-low`, `abs(high-prev_close)`, `abs(low-prev_close)`; price-level reference. |
| `ATR_14_pct` | `ATR_14 / close` | 14 candles | Scale-free ATR. |
| `volume_change` | `volume / volume.shift(1) - 1` | 1 candle | Undefined when the prior volume is zero. |
| `volume_SMA_20` | Rolling arithmetic mean of volume | 20 candles | Price/volume-level reference column. |
| `volume_zscore` | `(volume - rolling_mean_20) / rolling_sample_std_20` | 20 candles | Undefined when rolling volume standard deviation is zero. |
| `high_low_range` | `(high - low) / close` | Current candle | Relative candle range. |
| `body_size` | `(close - open) / close` | Current candle | Signed relative body. |
| `candle_dir` | `sign(close - open)` | Current candle | `-1`, `0`, or `1`. |
| `upper_wick` | `(high - max(open, close)) / close` | Current candle | Relative upper wick. |
| `lower_wick` | `(min(open, close) - low) / close` | Current candle | Relative lower wick. |
| `bollinger_width` | `(upper_20 - lower_20) / SMA_20` | 20 candles | Bands are `SMA_20 +/- 2 * rolling_sample_std_20`. |
| `bollinger_position` | `(close - lower_20) / (upper_20 - lower_20)` | 20 candles | Undefined (`NaN`) when band width is zero. |

The price-level reference columns excluded from model input are `SMA_5`, `SMA_20`, `EMA_9`, `EMA_21`, `MACD`, `MACD_signal`, `ATR_14`, and `volume_SMA_20`. The `MODEL_FEATURES` constant lists the scale-free model inputs. No labels or targets are generated.

## Processing Rules

1. Sort by symbol and candle open time before calculating features.
2. Keep only rows where `is_closed` is true.
3. Every feature at time `t` uses only candle `t` and earlier candles.
4. Do not fill missing minutes. Each gap starts a new `segment_id`; features use only candles in their segment. `gap_before_min` records the elapsed minutes from the previous candle, and `feature_ready` is false until every model feature is available.
5. Do not fit scalers, imputers, or any learned preprocessing in this component.
6. Do not create labels or targets.
7. Drop duplicate `(symbol, open_time)` rows, keeping the last input row.
8. Feature set v1 supports only the `1m` interval; other intervals raise `ValueError`.
