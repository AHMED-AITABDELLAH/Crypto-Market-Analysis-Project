# Model Training and Anomaly Detection

This document covers the active XGBoost volatility model and the anomaly detectors. The standalone real-time scoring logic is not connected to the Airflow DAG.

## Supervised models

The volatility model uses exactly `MODEL_FEATURES` from `ml/features/feature_engineering.py` and Gold feature-set `v1`. Its target is constructed separately from the feature matrix.

| Registered model | Target | Baseline |
| --- | --- | --- |
| `xgboost_volatility_regressor` | Sample standard deviation (`ddof=1`) of the next 15 one-minute close-to-close fractional returns | Current `realized_vol_15m` |

The target requires 15 future closed, consecutive candles. Rows whose target windows cross a gap or a chronological partition boundary are excluded. Training uses a 70/15/15 chronological split. Validation selects boosting rounds; the test partition is scored once. Training stores only held-out test predictions in `gold.market_predictions` with `scoring_context = 'historical_test'`.

The regression output is stored in `prediction_value` and retains its text representation in `prediction` for compatibility.

## Database migration

`database/019_model_output_lineage.sql` adds the numeric prediction, scoring context, and anomaly run ID fields without deleting existing rows. Legacy rows are marked `legacy_unclassified`; the migration does not guess which old predictions were test or live output. `database/001_initialize_database.sql` contains the matching fresh-install schema. Apply migration 019 manually to an existing database using the command below.

To apply the migration directly to an existing local Compose database:

```powershell
Get-Content database/019_model_output_lineage.sql -Raw | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

The migration makes `scoring_context` part of each output table's composite key. This lets the same model version/candle retain separate historical-test, replay, and live records. The upserts in `database/020_upsert_market_prediction.sql` and `database/021_upsert_market_anomaly.sql` use those keys, so a retry updates the same context/model/candle record.

## Historical anomaly detectors

### Rule baseline

`scripts.anomaly_detection.run_rule_detector` scores a bounded historical range using only earlier candles for its references. Calculations restart at feature segment boundaries.

Defaults are configurable through `.env`:

- Volume reference: median of up to 60 previous candles, with at least 20 observations. Flag high volume at 3 times the median or more, and low volume at one quarter of the median or less.
- Price movement: flag a one-minute absolute return of at least `0.001` (0.1%) and at least 4 times the standard deviation of up to 60 prior one-minute returns. A small reference-volatility floor avoids division by zero.
- Score: larger means more anomalous. It is the greatest normalized severity across triggered rules. Reason strings identify the volume ratio and/or return z-score.
- Rule model name/version: `rule_based_market_anomaly` / `ANOMALY_RULES_VERSION`. Bump the version when changing rule behavior or its defaults.

Example:

```powershell
python -m scripts.anomaly_detection.run_rule_detector `
  --symbol BTCUSDT `
  --start "2026-10-21T19:09:00Z" `
  --end "2026-12-12T15:42:00Z"
```

Only detected events are written, with `scoring_context = 'historical_replay'`.

### Isolation Forest

`scripts.anomaly_detection.train_isolation_forest` fits on the earliest 70% of ready BTCUSDT feature rows, evaluates candidates on the next 15%, and scores the final 15% once. It tests estimator counts, sample sizes, and 1%/2% contamination thresholds. Since there are no verified anomaly labels, validation agreement with the rule detector is only a selection proxy; it is not an accuracy measure. The threshold is stored on the registered model, and the score convention is `-score_samples`, so larger values always mean more anomalous.

Example:

```powershell
python -m scripts.anomaly_detection.train_isolation_forest --symbol BTCUSDT
```

The command tracks and registers `isolation_forest_market_anomaly_detector`, compares rule and Isolation Forest rates/overlap/ranks on the same held-out rows, writes only held-out detected events, and prints representative high-score events. No ground-truth performance claim is made.

## Real-time anomaly scoring logic

`scripts.anomaly_detection.realtime.score_anomaly_keys()` accepts ready Gold candle keys and scores them with the same rules used by historical detection. If a pinned Isolation Forest version and accessible MLflow registry are configured, it scores that model too; a load failure falls back to rules. This code does not change or hook into the Kafka/Airflow DAG and never trains a model during scoring. Its outputs use `scoring_context = 'live'` and retain candle, feature-set, detector version, and (for ML) source run lineage.

Set these values in the scoring process environment for live ML scoring:

```text
MLFLOW_TRACKING_URI=<tracking URI reachable by the scoring process>
ANOMALY_ISOLATION_FOREST_MODEL_VERSION=<registered version printed by training>
```

The tracking endpoint and artifact store must be reachable by both training and scoring processes. If no pinned version is configured, rule scoring still runs and the callable reports that the ML detector was skipped.

To replay a bounded historical period through the same scoring code:

```powershell
python -m scripts.anomaly_detection.replay_anomalies `
  --symbol BTCUSDT `
  --start "2026-12-01T00:00:00Z" `
  --end "2026-12-01T06:00:00Z"
```

Replay writes use `scoring_context = 'historical_replay'`, separate from live rows.

## Robustness and output report

`scripts.model_training.run_rolling_robustness` trains the volatility model on the early chronological split, uses validation to select boosting rounds, and evaluates the held-out tail in three ordered windows against persistence. It also fits an Isolation Forest on the early anomaly period, fixes the threshold from validation, and reports per-window anomaly rate, rule overlap, score distribution, and feature drift. Results are logged to `crypto-rolling-robustness`; no training/validation predictions are written to the prediction table.

```powershell
python -m scripts.model_training.run_rolling_robustness --symbols BTCUSDT --test-windows 3
python -m scripts.anomaly_detection.report_recent_outputs --days 1 --limit 100
```

The recent-output report includes prediction/anomaly type, candle time, model and feature versions, scoring context, values, confidence/score, and detector reason.

## Dependencies and verification limits

Offline training dependencies are isolated in `ml/requirements-training.txt`. Any process loading the registered Isolation Forest needs compatible MLflow and scikit-learn versions.

Host-side Python does not automatically read `.env`. Set `DATABASE_URL` and `MLFLOW_TRACKING_URI` in the shell (or pass the tracking URI on the command line) before running training commands.

Unit tests cover future-label alignment, gap exclusion, boundary purging, exact model features, held-out prediction context, rule scoring, scoring fallback behavior, and ordered robustness windows. Real training, registry registration, historical rule scoring, and held-out anomaly scoring were run on BTCUSDT by the user on 2026-12-14; results are recorded in the project progress handoff. Database-backed live scoring is still unverified and is not wired into Airflow. Historical test metrics describe historical performance only; they do not establish profitability or future performance.
