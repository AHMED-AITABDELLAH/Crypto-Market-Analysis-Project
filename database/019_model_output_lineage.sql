-- Extend model output tables without removing or rewriting existing records.
ALTER TABLE gold.market_predictions
    ADD COLUMN IF NOT EXISTS prediction_value DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS scoring_context TEXT NOT NULL DEFAULT 'legacy_unclassified';

ALTER TABLE gold.market_anomalies
    ADD COLUMN IF NOT EXISTS scoring_context TEXT NOT NULL DEFAULT 'legacy_unclassified',
    ADD COLUMN IF NOT EXISTS mlflow_run_id TEXT;

-- Context is part of output identity so historical-test and live/replay rows
-- for the same model version and candle can coexist without overwriting.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'gold.market_predictions'::regclass
          AND contype = 'p'
          AND pg_get_constraintdef(oid) ILIKE '%scoring_context%'
    ) THEN
        ALTER TABLE gold.market_predictions DROP CONSTRAINT IF EXISTS market_predictions_pkey;
        ALTER TABLE gold.market_predictions
            ADD CONSTRAINT market_predictions_pkey PRIMARY KEY (
                symbol, interval, open_time, feature_set_version, model_name,
                model_version, scoring_context
            );
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'gold.market_anomalies'::regclass
          AND contype = 'p'
          AND pg_get_constraintdef(oid) ILIKE '%scoring_context%'
    ) THEN
        ALTER TABLE gold.market_anomalies DROP CONSTRAINT IF EXISTS market_anomalies_pkey;
        ALTER TABLE gold.market_anomalies
            ADD CONSTRAINT market_anomalies_pkey PRIMARY KEY (
                symbol, interval, open_time, feature_set_version, model_name,
                model_version, scoring_context
            );
    END IF;
END;
$$;

CREATE INDEX IF NOT EXISTS idx_market_predictions_context_time
    ON gold.market_predictions (scoring_context, open_time DESC);
CREATE INDEX IF NOT EXISTS idx_market_anomalies_context_time
    ON gold.market_anomalies (scoring_context, open_time DESC);
