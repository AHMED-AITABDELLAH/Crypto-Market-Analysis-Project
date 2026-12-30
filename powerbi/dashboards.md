# Tableaux de bord Power BI : Crypto Market Analysis

Rapport Power BI à trois pages sur la paire BTCUSDT (bougies d'une minute), connecté à PostgreSQL en **DirectQuery**. Sauf indication contraire, les visuels couvrent les 24 dernières heures, en UTC.

## Source des données

| Vue PostgreSQL | Contenu | Tables d'origine |
|---|---|---|
| `bi_market` | Bougies et indicateurs | `silver.candles`, `gold.market_features` |
| `bi_predictions` | Prédictions en direct | `gold.market_predictions` |
| `bi_anomalies` | Anomalies détectées | `gold.market_anomalies` |
| `bi_symbols` | Liste des paires | `silver.candles` |

Les vues doivent être recréées après une remise à zéro de la base (`create_views.sql`).

## 1. Overview : analyse des bougies

Aucun contenu de machine learning sur cette page.

![Overview](images/overview.png)

| Élément | Signification |
|---|---|
| Latest Price | Dernier prix de clôture et écart en dollars |
| Change (24h) | Variation en pourcentage |
| Volume 24h | Volume en BTC et valeur approximative en dollars |
| High 24h / Low 24h | Plus haut et plus bas |
| Range 24h | Plus haut moins plus bas |
| VWAP 24h | Prix moyen pondéré par le volume |
| Bullish Candles | Part des bougies qui clôturent au-dessus de leur ouverture |
| BTCUSDT · 1m Candles | Graphique en chandeliers (les données chargées sont en 1m) |
| Volume (BTC / min) | Volume échangé par minute |
| Realized Volatility (15m) | Volatilité observée sur les 15 minutes précédentes |

### Indicateurs techniques

| Indicateur | Lecture |
|---|---|
| RSI 14 | Plus de 70 : surachat. Moins de 30 : survente |
| MACD | Positif : élan haussier. Négatif : élan baissier |
| ATR 14 | Amplitude moyenne d'une bougie |
| Bollinger Position | Proche de 0 : bas de la bande. Proche de 1 : haut |
| Volume Z-Score | Au-delà de 2 ou sous -2 : volume inhabituel |
| EMA 9 / SMA 20 | Bullish si l'EMA 9 est au-dessus de la SMA 20 |

## 2. ML Insights : prévisions et alertes

![ML Insights](images/ml-insights.png)

| Élément | Signification |
|---|---|
| Price Direction Forecast | UP, DOWN ou SIDEWAYS à 15 minutes (XGBoost) |
| Volatility Forecast | Volatilité prévue à 15 minutes (XGBoost) |
| Market Regime | Type de marché actuel (K-Means) |
| Anomaly Status | Dernière anomalie détectée (Isolation Forest) |
| Model Confidence | Confiance moyenne des prédictions sur 24 h. Ce n'est pas un taux de réussite |
| Price Swings | Volatilité prévue comparée à la volatilité observée |
| Anomaly Score | Score des anomalies dans le temps |
| Direction Forecasts | Répartition des directions prévues |
| Market Regimes | Répartition des régimes |
| Models in Production | Rappel des quatre modèles utilisés |

## 3. Data Quality : fiabilité des données

![Data Quality](images/data-quality.png)

| Élément | Signification |
|---|---|
| Latest Candle UTC | Heure de la dernière bougie |
| Minutes Since Candle | Retard des données |
| Candles Loaded | Bougies présentes |
| Missing Minutes | Minutes sans bougie |
| Rows Without Indicators | Bougies sans indicateurs calculés |
| Candles Volume Timeline | Les zones vides montrent les données manquantes |

## Limites

- Les prévisions sont indicatives et ne constituent pas un conseil d'investissement. La direction est peu fiable.
- Une courbe qui traverse une période vide en ligne droite relie deux points : ce ne sont pas des données observées.
- Les captures montrent des trous : 692 bougies présentes et 748 minutes manquantes au moment de la capture.
- Le régime en direct demande environ deux heures de données presque continues.
