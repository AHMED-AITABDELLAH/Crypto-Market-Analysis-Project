# Model Training and Anomaly Detection

This document covers the model contracts and the training/live-scoring tasks connected to Airflow.

## Model code responsibilities and cleanup direction

The project has four output types: price direction, volatility, market regime,
and anomalies. Direction and volatility are supervised targets. Regime is
unsupervised clustering, and anomaly detection is a separate detector; neither
uses the same target-label/evaluation contract as direction or volatility.

Use these responsibilities when organizing future changes:

```text
ml/data/          Load and validate rows
ml/features/      Shared, past-only feature engineering (single feature contract)
ml/targets/       Define supervised answers from historical outcomes
ml/direction/     Direction model implementations
ml/volatility/    Volatility model implementations
ml/regime/        Regime clustering implementations
ml/anomalies/     Anomaly scoring and evaluation
ml/evaluation/    Shared comparisons and target-specific metric helpers
ml/training/      Training dataset builders and shared training utilities
ml/tracking/      MLflow settings, runs, registry versions and aliases

scripts/          Numbered Airflow tasks grouped by DAG folder
airflow/dags/     Task order, dependencies, schedules and retries
database/         SQL contracts and migrations
```

Avoid adding a second implementation of a metric just to re-export it from a
different module. Keep one source of truth and have callers import it.
Model implementations and direct experimentation entry points belong in `ml/`.
`scripts/` holds numbered task modules imported by Airflow; shared integration
code belongs under `services/`.

### Current target and evaluation contracts

- `ml/targets/direction_target.py` compares the close at time `t` with the
  close 15 rows later. It labels returns at or below -0.1% as `DOWN`, at or
  above +0.1% as `UP`, and returns strictly between those limits as
  `SIDEWAYS`.
- `ml/targets/volatility.py` labels each ready feature row with the sample
  standard deviation of the next 15 one-minute returns. It requires all 15
  future candles to be closed, consecutive, and within the same time horizon.
- `ml/evaluation/direction_evaluation.py` reports macro-F1, accuracy, precision,
  recall, ROC-AUC, and log loss.
- `ml/evaluation/volatility_evaluation.py` reports MAE, RMSE, and R-squared
  in the target scale via `regression_metrics`.
- `ml/evaluation/regime_evaluation.py` reports clustering quality and stability.
- `ml/anomalies/isolation_forest/validate.py` and the replay modules provide
  anomaly evaluation helpers. Without confirmed anomaly labels, agreement with
  rule detections is a proxy, not ground-truth accuracy.

The following consistency fixes are now in the code:

1. Direction labels check that the candle 15 rows later is exactly 15 minutes
   later, so a missing-minute gap does not create a target.
2. `ml/evaluation/comparison.py` ranks direction candidates by validation
   macro-F1, regime candidates by validation silhouette, and volatility
   candidates by validation MAE. Test metrics remain in the comparison
   report for final context but are not the selection criterion.
3. Canonical direction, regime, and volatility metric implementations live in
   `ml/evaluation/`; the shared volatility regression metrics moved to
   `ml/evaluation/volatility_evaluation.py`.
4. Shared MLflow URI/experiment setup and model-registry helpers live in
   `ml/tracking/`; existing training callers use those shared helpers.
5. Training and live scoring share the CamelCase `MODEL_FEATURES` contract from
   `ml/features/feature_engineering.py` (the Gold loaders select the snake_case
   table columns under those names). Direction and regime models registered
   before this unification need one retraining run so their stored feature
   names match the live scorer.

Direction training compares Logistic Regression and XGBoost. Regime training
compares K-Means and Gaussian Mixture. Volatility uses the XGBoost regressor.
Anomaly training evaluates one Isolation Forest detector; causal
rules remain available as the cold-start fallback.

### Intended Airflow workflows

Training and live scoring are separate workflows. Ingestion continues writing
Bronze/Silver/Gold data if a trained model is not available. The previously
committed generated artifacts were removed from Git; live tasks use registered
MLflow `champion` aliases when available and cleanly skip missing supervised
models. Anomaly scoring uses causal rules until its Isolation Forest champion
is registered. No generated local model artifacts are required in Git.

```text
Retraining:
prepare historical data
  ├─ train direction candidate 1 ─┐
  ├─ train direction candidate 2 ─┴─ compare on validation ─ register winner
  ├─ train volatility candidates ─── compare on validation ─ register winner
  ├─ train regime candidates ─────── compare clustering results ─ register winner
  └─ train/evaluate anomaly detector ─────────────────────────── register detector

Prediction after Gold feature generation:
select ready feature row
  ├─ predict direction ─┐
  ├─ predict volatility ┤
  ├─ classify regime ───┼─ publish prediction/anomaly events to Kafka
  └─ score anomalies ───┘                 └─ save output history to PostgreSQL
```

The graphs are implemented by `airflow/dags/ml_retraining_dag.py` and the
prediction tail of `airflow/dags/realtime_kline_dag.py`. Candidate wrappers
remain in the existing `ml/` training and anomaly modules. Numbered Airflow
task wrappers live under
`scripts/ml_model_retraining/` and `scripts/realtime_kline_ingestion/`; shared
live scoring integration is in `services/predictions/live_prediction_service.py`,
and model promotion is in `ml/tracking/model_promotion.py`. The
prediction event contract is JSON-serializable and shared across all four
output branches.

## Supervised models

The volatility model uses exactly `MODEL_FEATURES` from `ml/features/feature_engineering.py` and Gold feature-set `v1`. Its target is constructed separately from the feature matrix.

| Registered model | Target | Baseline |
| --- | --- | --- |
| `xgboost_volatility_regressor` | Sample standard deviation (`ddof=1`) of the next 15 one-minute close-to-close fractional returns | Current `realized_vol_15m` |

The target requires 15 future closed, consecutive candles. Rows whose target windows cross a gap or a chronological partition boundary are excluded. Training uses a 70/15/15 chronological split. Validation selects boosting rounds; the test partition is scored once. Training stores only held-out test predictions in `gold.market_predictions` with `scoring_context = 'historical_test'`.

The regression output is stored in `prediction_value` and retains its text representation in `prediction` for compatibility.

## Database migration

`database/019_model_output_lineage.sql` adds the numeric prediction, scoring context, and anomaly run ID fields without deleting existing rows. Legacy rows are marked `legacy_unclassified`; the migration does not guess which old predictions were test or live output. `database/001_initialize_database.sql` contains the matching fresh-install schema. The Compose `airflow-init` service applies migration 019 during startup, and the command below can apply it manually to an existing local database when needed.

To apply the migration directly to an existing local Compose database:

```powershell
Get-Content database/019_model_output_lineage.sql -Raw | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

The migration makes `scoring_context` part of each output table's composite key. This lets the same model version/candle retain separate historical-test, replay, and live records. The upserts in `database/020_upsert_market_prediction.sql` and `database/021_upsert_market_anomaly.sql` use those keys, so a retry updates the same context/model/candle record.

## Historical anomaly detectors

### Rule baseline

`ml.anomalies.isolation_forest.rule_replay` scores a bounded historical range using only earlier candles for its references. Calculations restart at feature segment boundaries.

Defaults are configurable through `.env`:

- Volume reference: median of up to 60 previous candles, with at least 20 observations. Flag high volume at 3 times the median or more, and low volume at one quarter of the median or less.
- Price movement: flag a one-minute absolute return of at least `0.001` (0.1%) and at least 4 times the standard deviation of up to 60 prior one-minute returns. A small reference-volatility floor avoids division by zero.
- Score: larger means more anomalous. It is the greatest normalized severity across triggered rules. Reason strings identify the volume ratio and/or return z-score.
- Rule model name/version: `rule_based_market_anomaly` / `ANOMALY_RULES_VERSION`. Bump the version when changing rule behavior or its defaults.

Example:

```powershell
python -m ml.anomalies.isolation_forest.rule_replay `
  --symbol BTCUSDT `
  --start "2026-10-21T19:09:00Z" `
  --end "2026-12-12T15:42:00Z"
```

Only detected events are written, with `scoring_context = 'historical_replay'`.

### Isolation Forest

`scripts/ml_model_retraining/task_10_train_anomaly.py` (Airflow `ml_retraining_dag`) fits on the earliest 70% of ready BTCUSDT feature rows, evaluates candidates on the next 15%, and scores the final 15% once. It tests estimator counts, sample sizes, and 1%/2% contamination thresholds. Since there are no verified anomaly labels, validation agreement with the rule detector is only a selection proxy; it is not an accuracy measure. The threshold is stored on the registered model, and the score convention is `-score_samples`, so larger values always mean more anomalous.

Example:

Training runs through `scripts/ml_model_retraining/task_10_train_anomaly.py` in the Airflow `ml_retraining_dag`. It tracks and registers `isolation_forest_market_anomaly_detector`, compares rule and Isolation Forest rates/overlap/ranks on the same held-out rows, writes only held-out detected events, and prints representative high-score events. No ground-truth performance claim is made.

## Real-time anomaly scoring logic

`ml.anomalies.isolation_forest.realtime_scoring.score_anomaly_keys()` accepts ready Gold candle keys and scores them with the same rules used by historical detection. If a pinned Isolation Forest version and accessible MLflow registry are configured, it scores that model too; a load failure falls back to rules. This code does not change or hook into the Kafka/Airflow DAG and never trains a model during scoring. Its outputs use `scoring_context = 'live'` and retain candle, feature-set, detector version, and (for ML) source run lineage.

Set these values in the scoring process environment for live ML scoring:

```text
MLFLOW_TRACKING_URI=<tracking URI reachable by the scoring process>
ANOMALY_ISOLATION_FOREST_MODEL_VERSION=<registered version printed by training>
```

The tracking endpoint and artifact store must be reachable by both training and scoring processes. If no pinned version is configured, rule scoring still runs and the callable reports that the ML detector was skipped.

To replay a bounded historical period through the same scoring code:

```powershell
python -m ml.anomalies.isolation_forest.replay `
  --symbol BTCUSDT `
  --start "2026-12-01T00:00:00Z" `
  --end "2026-12-01T06:00:00Z"
```

Replay writes use `scoring_context = 'historical_replay'`, separate from live rows.

## Robustness and output report

`ml.training.run_rolling_robustness` trains the volatility model on the early chronological split, uses validation to select boosting rounds, and evaluates the held-out tail in three ordered windows against persistence. It also fits an Isolation Forest on the early anomaly period, fixes the threshold from validation, and reports per-window anomaly rate, rule overlap, score distribution, and feature drift. Results are logged to `crypto-rolling-robustness`; no training/validation predictions are written to the prediction table.

```powershell
python -m ml.training.run_rolling_robustness --symbols BTCUSDT --test-windows 3
python -m ml.anomalies.isolation_forest.report_recent_outputs --days 1 --limit 100
```

The recent-output report includes prediction/anomaly type, candle time, model and feature versions, scoring context, values, confidence/score, and detector reason.

## Dependencies and verification limits

Offline training dependencies are isolated in `ml/requirements-training.txt`. Any process loading the registered Isolation Forest needs compatible MLflow and scikit-learn versions.

Host-side Python does not automatically read `.env`. Set `DATABASE_URL` and `MLFLOW_TRACKING_URI` in the shell (or pass the tracking URI on the command line) before running training commands.

Existing unit tests cover future-label alignment, gap exclusion, boundary purging, exact model features, held-out prediction context, rule scoring, fallback behavior, and ordered robustness windows. The new Airflow model DAG wiring has only received syntax and Compose configuration checks; a live training run, MLflow model registration, and database-backed scoring still need an environment run. Historical test metrics describe historical performance only; they do not establish profitability or future performance.
