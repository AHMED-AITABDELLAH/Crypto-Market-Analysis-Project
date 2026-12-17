-- Dashboard/report query for recent predictions and anomalies.
SELECT 'prediction' AS output_type,
       symbol, interval, open_time, feature_set_version, model_name,
       model_version, scoring_context, prediction AS output_value,
       prediction_value AS numeric_value, confidence, NULL::double precision AS anomaly_score,
       NULL::text AS reason, predicted_at AS recorded_at
FROM gold.market_predictions
WHERE open_time >= %(since)s
UNION ALL
SELECT 'anomaly' AS output_type,
       symbol, interval, open_time, feature_set_version, model_name,
       model_version, scoring_context, NULL::text AS output_value,
       NULL::double precision AS numeric_value, NULL::double precision AS confidence,
       anomaly_score, reason, detected_at AS recorded_at
FROM gold.market_anomalies
WHERE open_time >= %(since)s
ORDER BY open_time DESC, output_type, model_name, model_version
LIMIT %(limit)s;
