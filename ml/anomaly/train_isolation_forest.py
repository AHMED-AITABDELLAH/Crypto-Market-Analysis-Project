"""
ml/anomaly/train_isolation_forest.py
====================================
Entraînement + évaluation d'Isolation Forest avec tracking MLflow de TOUS
les runs (méthodologie validée ensemble : on track tout, on compare tous
les runs, et seul le futur champion sera enregistré dans le Model Registry —
l'enregistrement se fait APRÈS comparaison, jamais pendant).

Lancer :  python -m ml.anomaly.train_isolation_forest
UI     :  mlflow ui --backend-store-uri ./mlruns   (puis http://127.0.0.1:5000)
"""

import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import IsolationForest

from ml.config import RANDOM_STATE
from ml.data.load_data import load_market_features
from ml.anomaly.prepare_dataset import (
    make_anomaly_dataset_unsupervised,
    ANOMALY_FEATURES,
    PROXY_RET_Q,
    PROXY_VOL_Z,
)
from ml.anomaly.evaluate import unsupervised_report, proxy_metrics

# Hyperparamètres (un seul endroit, facile à faire varier entre les runs)
N_ESTIMATORS = 300      # arbres : plus = scores plus stables, rendements décroissants
MAX_SAMPLES = 256       # sous-échantillon par arbre (recommandation Liu et al. 2008)
CONTAMINATION = 0.005   # proportion attendue d'anomalies -> seuil = quantile 99.5% train

EXPERIMENT_NAME = "anomaly_detection"


def main() -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 1) Données + dataset non supervisé (split chronologique + proxy anti-fuite)
    df = load_market_features()
    ds = make_anomaly_dataset_unsupervised(df)

    with mlflow.start_run(run_name=f"iforest_n{N_ESTIMATORS}_c{CONTAMINATION}") as run:
        # 2) Entraînement : UNIQUEMENT sur train, features stationnaires, sans label.
        #    Isolation Forest isole chaque point : une minute "normale" nécessite
        #    beaucoup de coupures pour être isolée ; une minute atypique très peu.
        model = IsolationForest(
            n_estimators=N_ESTIMATORS,
            max_samples=MAX_SAMPLES,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(ds["train"]["X"])
        print("[fit] IsolationForest entraîné sur train")

        # 3) Score = -decision_function : PLUS GRAND = PLUS ANORMAL
        scores = {k: -model.decision_function(v["X"]) for k, v in ds.items()}

        # 4) Seuil calé sur TRAIN uniquement -> taux d'alerte train ≈ contamination
        thr = float(np.quantile(scores["train"], 1.0 - CONTAMINATION))
        print(f"[thr] seuil de score calé sur TRAIN: {thr:.6f}")

        # 5) Voie A — diagnostics non supervisés (évaluation principale)
        diag = unsupervised_report(scores["test"], thr,
                                   ds["test"]["X"], times=ds["test"]["times"])

        # 6) Voie B — métriques vs proxy (secondaire, jamais une vérité terrain)
        met_val = proxy_metrics(scores["val"], ds["val"]["proxy"], thr, label="val")
        met_test = proxy_metrics(scores["test"], ds["test"]["proxy"], thr, label="test")

        # 7) Tracking MLflow : on log TOUT (params + métriques + modèle)
        mlflow.log_params({
            "n_estimators": N_ESTIMATORS,
            "max_samples": MAX_SAMPLES,
            "contamination": CONTAMINATION,
            "random_state": RANDOM_STATE,
            "n_features": len(ANOMALY_FEATURES),
            "n_train": len(ds["train"]["X"]),
            "n_val": len(ds["val"]["X"]),
            "n_test": len(ds["test"]["X"]),
            "score_threshold": thr,
            "proxy_ret_q": PROXY_RET_Q,
            "proxy_vol_z": PROXY_VOL_Z,
        })
        mlflow.log_metrics({
            "alert_rate_train": float((scores["train"] > thr).mean()),
            "alert_rate_val": float((scores["val"] > thr).mean()),
            "alert_rate_test": diag["alert_rate"],
            "alerts_per_day_median_test": diag.get("alerts_per_day_median", 0.0),
            **{f"val_{k}": v for k, v in met_val.items()},
            **{f"test_{k}": v for k, v in met_test.items()},
        })
        mlflow.set_tags({
            "task": "anomaly_detection",
            "model_family": "isolation_forest",
            "status": "candidate",   # champion décidé APRÈS comparaison des runs
            "eval_reference": "proxy_pseudo_labels_NOT_ground_truth",
        })
        mlflow.sklearn.log_model(
            model,
            name="model",   # 'name' remplace artifact_path (déprécié dans ta version de MLflow)
            input_example=ds["train"]["X"][:5],
            # skops = sérialisation sécurisée : il bloque les types internes non
            # déclarés. IsolationForest contient des arbres -> on déclare CE type
            # comme sûr. C'est notre modèle, entraîné localement : confiance légitime.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"[mlflow] run_id={run.info.run_id} — compare ce run dans l'UI "
              "avant de déclarer un champion.")


if __name__ == "__main__":
    main()