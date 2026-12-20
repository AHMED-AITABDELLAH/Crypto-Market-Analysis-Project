"""
Configuration centrale du pipeline ML.
Toutes les constantes partagées vivent ICI (jamais dupliquées dans les scripts).
"""
import os

# ---------- Connexion PostgreSQL (container Docker -> host) ----------
# Le container publie 5432:5432 -> accessible via localhost depuis ta machine.
DB_USER     = os.getenv("PG_USER", "crypto_user")          # trouvé dans DataGrip
DB_PASSWORD = os.getenv("PG_PASSWORD", "change_me_for_local_development")  # celui de la connexion DataGrip
DB_NAME     = os.getenv("PG_NAME", "crypto_market")
DB_HOST     = os.getenv("PG_HOST", "localhost")
DB_PORT     = os.getenv("PG_PORT", "5432")

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

GOLD_SCHEMA     = "gold"
FEATURES_TABLE  = "market_features"
ANOMALIES_TABLE = "market_anomalies"

# ---------- Sélection des features ----------
# PRINCIPE CLÉ : on n'utilise JAMAIS les valeurs en unités de prix
# (open/high/low/close, sma_5, sma_20, ema_9, ema_21, macd, atr_14,
#  volume_sma_20). Une série de prix n'est PAS stationnaire : le train
# (prix ~45 000) et le test (prix ~55 000) auraient des distributions
# différentes -> le modèle apprendrait le niveau de prix, pas la dynamique.
# On utilise les versions NORMALISÉES déjà présentes dans ta table Gold.
FEATURE_COLUMNS = [
    # Rendements passés (information de momentum)
    "return_1m", "return_5m", "return_15m", "return_60m",
    # Prix relatif aux moyennes mobiles (ratio = sans unité)
    "price_to_sma_20", "ema_9_to_ema_21",
    # Oscillateurs / MACD normalisés
    "rsi_14", "macd_pct", "macd_signal_pct",
    # Volatilité réalisée + ATR relatif
    "realized_vol_5m", "realized_vol_15m", "realized_vol_60m", "atr_14_pct",
    # Volume (changement relatif + z-score)
    "volume_change", "volume_zscore",
    # Structure de la bougie (normalisée par le prix)
    "high_low_range", "body_size", "candle_dir", "upper_wick", "lower_wick",
    # Bollinger
    "bollinger_width", "bollinger_position",
]

# ---------- Tâche 1 : Direction ----------
HORIZON_MIN  = 15       # prédire la direction dans 15 minutes
DEADBAND_PCT = 0.001    # zone morte ±0.10% -> SIDEWAYS (à ajuster, voir §9)
DIRECTION_CLASSES = ["DOWN", "SIDEWAYS", "UP"]   # indices 0, 1, 2

# ---------- Split temporel (chronologique, jamais aléatoire) ----------
TRAIN_RATIO = 0.70      # ~345 000 lignes
VAL_RATIO   = 0.15      # ~74 000 lignes (choix d'hyperparamètres)
# le reste (~74 000) = TEST, métriques FINALES, touché UNE seule fois

RANDOM_STATE = 42

# ---------- Tâche 3 : Volatilité ----------
VOL_HORIZON_MIN = 60     # horizon de la volatilité future à prédire
EPS_LOG = 1e-12          # plancher anti log(0)
