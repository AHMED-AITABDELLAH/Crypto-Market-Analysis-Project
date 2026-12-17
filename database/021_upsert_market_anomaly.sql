INSERT INTO gold.market_anomalies (
    symbol, interval, open_time, feature_set_version, model_name, model_version,
    anomaly_score, reason, scoring_context, mlflow_run_id, detected_at
) VALUES (
    %(symbol)s, %(interval)s, %(open_time)s, %(feature_set_version)s,
    %(model_name)s, %(model_version)s, %(anomaly_score)s, %(reason)s,
    %(scoring_context)s, %(mlflow_run_id)s, now()
)
ON CONFLICT (
    symbol, interval, open_time, feature_set_version, model_name, model_version,
    scoring_context
)
DO UPDATE SET
    anomaly_score = EXCLUDED.anomaly_score,
    reason = EXCLUDED.reason,
    scoring_context = EXCLUDED.scoring_context,
    mlflow_run_id = EXCLUDED.mlflow_run_id,
    detected_at = now();
