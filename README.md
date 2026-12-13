# Crypto Market Analysis

A DataOps and MLOps project for Binance cryptocurrency market data. It includes
real-time Kafka ingestion, historical recovery, PostgreSQL Bronze/Silver/Gold
layers, Airflow orchestration, reusable market features, and MLflow experiment
tracking.

## Stack

- Python
- Binance Spot REST API and WebSocket
- Apache Kafka
- PostgreSQL
- Apache Airflow
- pandas and NumPy
- MLflow
- Docker Compose
- Power BI (planned)

## Start the local stack

Copy `.env.example` to `.env` if needed, review the local settings, then run:

```powershell
docker compose up --build -d
```

The Airflow UI is at `http://localhost:8080`; MLflow is at
`http://localhost:5000`. The scheduler triggers the historical Kline DAG three
times sequentially whenever its container starts. The Binance publisher sends
real-time Kline updates to Kafka, where the Airflow watcher accepts closed
candles for processing.

For the data flow and service details, see
[`docs/raw-data-ingestion.md`](docs/raw-data-ingestion.md),
[`docs/gold-layer-and-feature-generation.md`](docs/gold-layer-and-feature-generation.md),
and [`docs/mlflow-and-experiment-tracking.md`](docs/mlflow-and-experiment-tracking.md).
