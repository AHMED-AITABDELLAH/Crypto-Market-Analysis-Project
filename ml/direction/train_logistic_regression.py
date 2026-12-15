"""
Tâche 1 — Logistic Regression (baseline linéaire, multiclass softmax).

Pipeline sklearn : StandardScaler -> LogisticRegression.
  - Le scaler est fit sur TRAIN uniquement puis transforme val/test
    (sinon les statistiques du test fuient dans l'entraînement).
  - class_weight="balanced" : pondère chaque classe par 1/fréquence.
    Nécessaire car les 3 classes ne sont pas équilibrées ; sans cela
    le modèle ignorerait les classes rares et l'accuracy mentirait.
  - C=1/lambda : force de régularisation L2 (plus petit = plus régularisé).
Chaque run est enregistré dans MLflow.
"""
import joblib
import mlflow
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from ml.config import RANDOM_STATE, HORIZON_MIN, DEADBAND_PCT
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.direction.prepare_dataset import make_direction_dataset
from ml.direction.evaluate import evaluate_classifier, print_final_report

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "direction"


def main():
    mlflow.set_experiment("direction_classification")
    df = clean_dataset(load_market_features())
    s = make_direction_dataset(df)

    with mlflow.start_run(run_name="logreg_v1"):
        model = Pipeline([
            ("scaler", StandardScaler()),           # fit sur train SEULEMENT
            ("clf", LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,                      # convergence du solveur lbfgs
                random_state=RANDOM_STATE,
            )),
        ])
        model.fit(s["X_train"], s["y_train"])

        # VALIDATION : sert à comparer/ajuster les modèles
        metrics_val = evaluate_classifier(model, s["X_val"], s["y_val"])
        # TEST : métriques FINALES (touchées une seule fois)
        metrics_test = evaluate_classifier(model, s["X_test"], s["y_test"])

        mlflow.log_params({
            "model": "LogisticRegression", "C": 1.0,
            "class_weight": "balanced",
            "horizon_min": HORIZON_MIN, "deadband_pct": DEADBAND_PCT,
            "n_train": len(s["y_train"]), "n_val": len(s["y_val"]),
            "n_test": len(s["y_test"]),
        })
        mlflow.log_metrics({**metrics_val,
                            **{f"test_{k}": v for k, v in metrics_test.items()}})

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        path = ARTIFACTS / "logistic_regression.joblib"
        joblib.dump(model, path)
        mlflow.log_artifact(str(path))

    print_final_report(model, s["X_test"], s["y_test"])


if __name__ == "__main__":
    main()