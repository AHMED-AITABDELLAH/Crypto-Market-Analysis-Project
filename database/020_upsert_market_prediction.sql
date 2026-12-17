INSERT INTO gold.market_predictions (
    symbol, interval, open_time, feature_set_version, model_name, model_version,
    prediction, prediction_value, confidence, scoring_context, predicted_at
) VALUES (
    %(symbol)s, %(interval)s, %(open_time)s, %(feature_set_version)s,
    %(model_name)s, %(model_version)s, %(prediction)s, %(prediction_value)s,
    %(confidence)s, %(scoring_context)s, now()
)
ON CONFLICT (
    symbol, interval, open_time, feature_set_version, model_name, model_version,
    scoring_context
)
DO UPDATE SET
    prediction = EXCLUDED.prediction,
    prediction_value = EXCLUDED.prediction_value,
    confidence = EXCLUDED.confidence,
    scoring_context = EXCLUDED.scoring_context,
    predicted_at = now();
