# Current project workflow

The real-time and historical paths share Silver candles and Gold features.
Real-time data travels through Kafka; historical recovery fetches directly from
Binance REST and is coordinated by Airflow.

```mermaid
flowchart TB
  subgraph services[Docker Compose services]
    kafka[(Kafka)]
    db[(PostgreSQL<br/>bronze / silver / gold)]
    airflow[Airflow]
    mlflow[MLflow]
    publisher[Binance WebSocket publisher]
    airflow --> mlflow
    kafka --> publisher
    airflow --> publisher
  end

  subgraph realtime[Event driven real-time path]
    raw[market.raw.spot.klines]
    watcher[Closed candle watcher]
    validate[Validate]
    bronze[(Bronze raw event)]
    silver[(Silver candle)]
    gold[(Gold features)]
    select[Select ready feature row]
    price[Predict price direction]
    volatility[Predict volatility]
    regime[Classify market regime]
    anomaly[Score anomaly]
    combine[Combine prediction events]
    output[market.processed.predictions]
    history[(PostgreSQL prediction history)]
    dashboard[Downstream dashboard consumer]

    publisher --> raw --> watcher --> validate --> bronze --> silver --> gold
    gold --> select
    select --> price
    select --> volatility
    select --> regime
    select --> anomaly
    price --> combine
    volatility --> combine
    regime --> combine
    anomaly --> combine
    combine --> output --> history
    output --> dashboard
  end

  subgraph historical[Historical initialization and recovery]
    startup[Compose startup trigger]
    prepare[Prepare coverage context]
    gaps[Find missing ranges]
    fetch[Fetch Binance REST candles]
    rawbatch[(Bronze historical batch)]
    batchetl[Validate and upsert]
    batchsilver[(Silver candles)]
    batchgold[(Gold features)]
    complete[Mark batch complete]
    startup --> prepare --> gaps --> fetch --> rawbatch --> batchetl --> batchsilver --> batchgold --> complete
  end

  subgraph training[Separate ML retraining DAG]
    prepareml[Check historical Gold rows]
    direction1[Train Logistic Regression]
    direction2[Train XGBoost direction]
    directioncompare[Compare direction validation scores and register winner]
    vol1[Train XGBoost volatility]
    volcompare[Register XGBoost volatility model]
    regime1[Train K-Means]
    regime2[Train Gaussian Mixture]
    regimecompare[Compare regime validation scores and register winner]
    anomalytrain[Train and evaluate Isolation Forest]
    anomalyregister[Register anomaly detector]
    prepareml --> direction1
    prepareml --> direction2
    prepareml --> vol1
    prepareml --> regime1
    prepareml --> regime2
    prepareml --> anomalytrain
    direction1 --> directioncompare
    direction2 --> directioncompare
    vol1 --> volcompare
    regime1 --> regimecompare
    regime2 --> regimecompare
    anomalytrain --> anomalyregister
  end

  db --- bronze
  db --- silver
  db --- gold
  db --- rawbatch
  db --- batchsilver
  db --- batchgold
  complete -. available training data .-> prepareml
```

## Runtime behavior

- The Kafka watcher starts the real-time DAG only for closed Binance klines.
  The DAG validates the event, stores it in Bronze, upserts Silver, and writes
  Gold features before it selects ready model input rows.
- Direction, volatility, regime, and anomaly scoring fan out after Gold is
  ready. The DAG combines serializable events, publishes them to
  `market.processed.predictions`, then saves output history to PostgreSQL.
- Missing registered supervised models return an empty branch result, so a
  first-time stack can continue ingestion. Anomaly rules provide scoring until
  the Isolation Forest champion is available.
- `ml_model_retraining` is a separate Airflow DAG and is paused on creation.
  Trigger it after enough historical Gold data is available. It trains the
  configured candidate models, selects by validation metrics, and updates MLflow
  `champion` aliases.
- Real-time and historical candles meet in `silver.candles`; Bronze tables stay
  separate because only real-time records have Kafka coordinates.
