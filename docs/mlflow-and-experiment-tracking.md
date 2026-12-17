# MLflow experiment tracking

## What Compose starts

The `mlflow` service runs the official MLflow tracking server at
`http://localhost:5000` by default. It provides the experiment UI and tracking
API. Airflow task containers connect to it at `http://mlflow:5000`; Python
scripts run directly on the host use `http://localhost:5000`.

To keep the local stack small, MLflow stores run metadata in SQLite and run
artifacts in its local artifact directory. Both are under the named
`mlflow_data` Docker volume, so restarting or recreating containers preserves
experiments and artifacts. The tracking port is bound to host loopback only.
This local setup does not add another PostgreSQL database or object-storage
service.

Start the service with the rest of the project:

```powershell
docker compose up --build -d
```

Open the UI at `http://localhost:5000`. To inspect the service:

```powershell
docker compose ps mlflow
docker compose logs mlflow
```

Set a host-side Python process to use the server with:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

Airflow receives `MLFLOW_TRACKING_URI=http://mlflow:5000` from Compose. A future
training or evaluation script can log experiments using the MLflow Python API:

```python
import mlflow

mlflow.set_experiment("crypto-market-analysis")

with mlflow.start_run(run_name="baseline"):
    mlflow.log_param("feature_set_version", "v1")
    mlflow.log_metric("validation_rmse", 0.0)
    # Add trained model and evaluation artifacts when the training workflow exists.
```

This infrastructure makes tracking available; it does not yet train a model,
register model versions, or populate `gold.market_predictions` and
`gold.market_anomalies`. Those require a model-training and scoring workflow.

## Version and references

The server image and Airflow client dependency are both pinned to MLflow
`3.18.1`. The server uses MLflow's documented tracking-server model with a
local SQLite backend and local artifacts, suitable for a single-machine
development stack. See the [MLflow self-hosting guide](https://mlflow.org/docs/latest/self-hosting/),
[tracking server guide](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/),
and [MLflow 3.18.1 package metadata](https://pypi.org/project/mlflow/3.18.1/).
