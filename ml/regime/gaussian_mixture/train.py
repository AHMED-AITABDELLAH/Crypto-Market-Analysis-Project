"""
Tâche 4 — Gaussian Mixture : clusters elliptiques + probabilités
d'appartenance (soft clustering). Sélection de k par BIC (plus petit =
mieux), la règle standard pour les modèles probabilistes. Même pipeline
d'évaluation que K-Means -> comparaison directe dans MLflow.
"""
import joblib
import mlflow
import pandas as pd
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ml.config import RANDOM_STATE
from ml.regime.gaussian_mixture.data import prepare_regime_data
from ml.regime.gaussian_mixture.test import evaluate_test
from ml.regime.gaussian_mixture.validate import validate
from ml.training.regime_data import REGIME_FEATURES
from ml.evaluation.regime_evaluation import (
    clustering_metrics,
    stability_ari,
    cluster_profile,
    name_clusters,
    reference_labels,
    coherence_ari,
)
from ml.tracking.mlflow_config import configure_tracking

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "regime"


def make_gmm(k: int) -> GaussianMixture:
    return GaussianMixture(n_components=k, covariance_type="full",
                           n_init=5, random_state=RANDOM_STATE)


def main():
    configure_tracking(mlflow, "market_regime")
    s = prepare_regime_data()

    scaler = StandardScaler().fit(s["X_train"])
    Xtr = scaler.transform(s["X_train"])
    Xval = scaler.transform(s["X_val"])
    Xte = scaler.transform(s["X_test"])

    print("\n--- Sélection de k (GMM, TRAIN, critère BIC) ---")
    bic = {}
    for k in range(2, 9):
        g = make_gmm(k).fit(Xtr)
        bic[k] = g.bic(Xtr)
        print(f"  k={k}: BIC={bic[k]:,.0f}  AIC={g.aic(Xtr):,.0f}")
    best_k = min(bic, key=bic.get)
    print(f"  -> k retenu (BIC min) : {best_k}")

    with mlflow.start_run(run_name=f"gmm_k{best_k}"):
        model = make_gmm(best_k).fit(Xtr)
        labels = model.predict(Xtr)
        m = clustering_metrics(Xtr, labels)
        stab = stability_ari(make_gmm, Xtr, best_k)
        coh = coherence_ari(labels, reference_labels(s["X_train"]))

        profile = cluster_profile(s["X_train"], labels)
        names = name_clusters(profile)
        print("\nProfil des clusters (moyennes NON scalées) :")
        print(profile.round(6).to_string())
        print(f"\nNommage d'après les moyennes : {names}")

        mlflow.log_params({"model": "GMM", "k": best_k, "covariance_type": "full",
                           "features": REGIME_FEATURES, "n_train": len(Xtr)})
        validation_metrics = validate(model, Xval)
        test_metrics = evaluate_test(model, Xte)
        mlflow.log_metrics({**m,
                            **{f"validation_{key}": value for key, value in validation_metrics.items()},
                            "stability_ari": stab, "coherence_ari": coh,
                            **{f"test_{key}": value for key, value in test_metrics.items()},
                            "bic": bic[best_k],
                            **{f"bic_k{k}": v for k, v in bic.items()}})

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        p = ARTIFACTS / "gmm_regime.joblib"
        joblib.dump({"scaler": scaler, "model": model, "k": best_k, "names": names}, p)
        mlflow.log_artifact(str(p))
        profile.round(6).to_csv(ARTIFACTS / "gmm_profile.csv")
        mlflow.log_artifact(str(ARTIFACTS / "gmm_profile.csv"))

    print(f"\n[FIN] silhouette={m['silhouette']:.4f}  stabilité ARI={stab:.3f}  "
          f"cohérence ARI={coh:.3f}")


if __name__ == "__main__":
    main()
