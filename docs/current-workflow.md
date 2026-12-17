# Current project workflow

This diagram shows the real-time and historical ingestion paths as currently
implemented. Both write to the same Silver candle table; historical ingestion
does not pass through Kafka.

```mermaid
flowchart TB
    subgraph compose[Docker Compose services]
        kafka[(Kafka)]
        postgres[(PostgreSQL<br/>bronze · silver · gold)]
        mlflow[MLflow tracking server<br/>UI: localhost:5000]
        airflow[Airflow<br/>API server · scheduler · DAG processor · triggerer]
        publisher[Binance WebSocket publisher]

        kafka -->|healthy| publisher
        kafka -->|watcher connects| airflow
        postgres -->|metadata and project data| airflow
        airflow -.->|tracking URI configured;<br/>no task logs runs yet| mlflow
        airflow -->|starts after watcher and scheduler are healthy| publisher
    end

    subgraph realtime[Real-time path · event driven]
        ws[Binance WebSocket<br/>BTCUSDT · 1 minute]
        topic[Kafka topic<br/>market.raw.spot.klines]
        watcher[Airflow Kafka watcher<br/>keeps closed candles only: k.x = true]
        validate[1 · Validate closed candle]
        rawrt[(Bronze<br/>raw_market_events<br/>payload + Kafka coordinates)]
        etlrt[3 · Normalize and upsert]
        silverrt[(Silver<br/>candles)]
        goldrt[4 · Generate Gold features]
        goldtable[(Gold<br/>market_features)]

        ws --> publisher --> topic --> watcher
        watcher --> validate --> rawrt --> etlrt --> silverrt --> goldrt --> goldtable
    end

    subgraph historical[Historical path · startup-triggered recovery]
        startup[Airflow scheduler starts]
        three[Triggers historical DAG<br/>3 sequential runs]
        prepare[1 · Read configuration<br/>and inspect Silver coverage]
        gaps[2 · Find missing candle ranges]
        rest[3 · Fetch missing candles<br/>Binance REST API]
        rawhist[(Bronze<br/>raw_historical_klines<br/>+ ingestion batch tracking)]
        etlhist[4 · Validate and upsert batch]
        silverhist[(Silver<br/>candles)]
        goldhist[5 · Generate Gold features]
        complete[6 · Mark historical batch complete]

        startup --> three --> prepare --> gaps --> rest --> rawhist --> etlhist --> silverhist --> goldhist --> complete
    end

    postgres --- rawrt
    postgres --- rawhist
    postgres --- silverrt
    postgres --- silverhist
    postgres --- goldtable
    postgres --- complete
```

## How to read it

- **Real-time:** the publisher sends every WebSocket update to Kafka. Airflow's
  watcher filters out updates until Binance marks the candle closed. The DAG
  stores the original event in Bronze, writes its normalized candle to Silver,
  then generates Gold features.
- **Historical/recovery:** the scheduler triggers three runs sequentially when
  its container starts. Each run compares configured coverage with Silver,
  fetches missing candles directly from Binance REST into the historical
  Bronze table, then processes them through Silver and Gold.
- **Shared data:** real-time and historical candles meet in `silver.candles`;
  the database key makes writes idempotent. Their Bronze tables are separate
  because only real-time records have Kafka topic/partition/offset metadata.
- **MLflow:** the server and Airflow tracking URI are configured, but no
  training or experiment-logging task currently creates MLflow runs.
