# Model layout

Canonical model implementations and training entry points are grouped by task
and algorithm under `ml/models`.

```text
ml/models/
├── anomaly/
│   ├── isolation_forest/
│   └── rule_based/
├── direction/
│   ├── logistic_regression/
│   └── xgboost/
├── regime/
│   ├── gaussian_mixture/
│   └── kmeans/
└── volatility/
    ├── random_forest/
    └── xgboost/
```

Shared model inputs, metrics, and registry helpers are centralized under
`ml/common`; the Gold feature generator stays in `ml/features`. ML training,
scoring, replay, and reporting commands live under `ml/models`; `scripts`
retains feature generation and ingestion commands.

The supplied `ml.zip` identifies Direction candidates as Logistic Regression
and XGBoost, and Regime candidates as KMeans and Gaussian Mixture. It contains
serialized `.joblib` models and result CSVs, but no training entry-point
scripts. Those ZIP artifacts are intentionally not included; the new trainers
read the project's existing Gold v1 data and log fresh models to MLflow.

Train from the project root after setting `DATABASE_URL` and
`MLFLOW_TRACKING_URI`:

```powershell
python -m ml.models.direction.logistic_regression.train --symbols BTCUSDT
python -m ml.models.direction.xgboost.train --symbols BTCUSDT --n-jobs -1
python -m ml.models.regime.kmeans.train --symbols BTCUSDT
python -m ml.models.regime.gaussian_mixture.train --symbols BTCUSDT
```

Each trainer registers its candidate and prints the run ID, registered model
version, model URI, and validation/test metrics. Use those IDs to download the
`registered_model` and `run-metadata` folders into
`ml/artifacts/initial_models/<task-model-version>/`.
