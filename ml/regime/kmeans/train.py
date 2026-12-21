"""
Tâche 4 — K-Means : sélection de k par Silhouette sur TRAIN (k=2..8),
ajustement final, profils + naming, stabilité, cohérence, drift test.
"""
import joblib
import mlflow
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ml.config import RANDOM_STATE
from ml.regime.kmeans.data import prepare_regime_data
from ml.regime.kmeans.test import evaluate_test
from ml.regime.kmeans.validate import validate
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


def make_kmeans(k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)


def main():
    configure_tracking(mlflow, "market_regime")
    s = prepare_regime_data()

    scaler = StandardScaler().fit(s["X_train"])   # fit sur TRAIN uniquement
    Xtr = scaler.transform(s["X_train"])
    Xval = scaler.transform(s["X_val"])
    Xte = scaler.transform(s["X_test"])

    # ---- Sélection de k (TRAIN, jamais test) ----
    print("\n--- Sélection de k (K-Means, TRAIN) ---")
    scores_k = {}
    for k in range(2, 9):
        m_k = make_kmeans(k).fit(Xtr)
        scores_k[k] = clustering_metrics(Xtr, m_k.labels_)
        print(f"  k={k}: silhouette={scores_k[k]['silhouette']:.4f}  "
              f"DB={scores_k[k]['davies_bouldin']:.4f}  "
              f"CH={scores_k[k]['calinski_harabasz']:.1f}")
    best_k = max(scores_k, key=lambda k: scores_k[k]["silhouette"])
    print(f"  -> k retenu (silhouette max) : {best_k}")

    with mlflow.start_run(run_name=f"kmeans_k{best_k}"):
        model = make_kmeans(best_k).fit(Xtr)
        m = clustering_metrics(Xtr, model.labels_)
        stab = stability_ari(make_kmeans, Xtr, best_k)
        labels_test = model.predict(Xte)
        coh = coherence_ari(model.labels_, reference_labels(s["X_train"]))

        profile = cluster_profile(s["X_train"], model.labels_)
        names = name_clusters(profile)
        print("\nProfil des clusters (moyennes NON scalées) :")
        print(profile.round(6).to_string())
        print(f"\nNommage d'après les moyennes : {names}")

        prop = pd.concat([
            pd.Series(model.labels_).value_counts(normalize=True).rename("train"),
            pd.Series(labels_test).value_counts(normalize=True).rename("test"),
        ], axis=1)
        print("\nProportions par cluster train vs test (drift) :")
        print(prop.round(3).to_string())

        mlflow.log_params({"model": "KMeans", "k": best_k,
                           "features": REGIME_FEATURES, "smooth_window": 120,
                           "n_train": len(Xtr)})
        validation_metrics = validate(model, Xval)
        test_metrics = evaluate_test(model, Xte)
        mlflow.log_metrics({**m,
                            **{f"validation_{key}": value for key, value in validation_metrics.items()},
                            "stability_ari": stab,
                            "coherence_ari": coh,
                            **{f"test_{key}": value for key, value in test_metrics.items()}})

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        p = ARTIFACTS / "kmeans_regime.joblib"
        joblib.dump({"scaler": scaler, "model": model, "k": best_k, "names": names}, p)
        mlflow.log_artifact(str(p))
        profile.round(6).to_csv(ARTIFACTS / "kmeans_profile.csv")
        mlflow.log_artifact(str(ARTIFACTS / "kmeans_profile.csv"))

    print(f"\n[FIN] silhouette={m['silhouette']:.4f}  stabilité ARI={stab:.3f}  "
          f"cohérence ARI={coh:.3f}  (cohérence = indicateur CIRCULAIRE)")


if __name__ == "__main__":
    main()
