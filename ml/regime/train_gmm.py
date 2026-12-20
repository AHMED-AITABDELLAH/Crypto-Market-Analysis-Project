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
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.training.regime_data import make_regime_dataset, REGIME_FEATURES
from ml.evaluation.regime_evaluation import (clustering_metrics, stability_ari,
                                             cluster_profile, name_clusters,
                                             reference_labels, coherence_ari)

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "regime"


def make_gmm(k: int) -> GaussianMixture:
    return GaussianMixture(n_components=k, covariance_type="full",
                           n_init=5, random_state=RANDOM_STATE)


def main():
    mlflow.set_experiment("market_regime")
    df = clean_dataset(load_market_features())
    s = make_regime_dataset(df)

    scaler = StandardScaler().fit(s["X_train"])
    Xtr = scaler.transform(s["X_train"])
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
        mlflow.log_metrics({**m, "stability_ari": stab, "coherence_ari": coh,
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
