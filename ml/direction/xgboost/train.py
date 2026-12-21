"""
Tâche 1 — XGBoost (gradient boosting d'arbres : capte les interactions
non linéaires entre indicateurs, ex. "RSI bas ET volume élevé").

Différences avec la LR :
  - PAS de scaler : les arbres découpent par seuils, l'échelle ne les
    affecte pas (une transformation monotone ne change rien).
  - Déséquilibre géré par sample_weight (poids 1/fréquence par classe),
    équivalent de class_weight="balanced".
  - early_stopping_rounds : l'entraînement s'arrête quand la log-loss de
    VALIDATION cesse de s'améliorer (jamais sur test !) -> anti-overfitting.
"""
import joblib
import mlflow
from pathlib import Path
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.config import RANDOM_STATE, HORIZON_MIN, DEADBAND_PCT
from ml.direction.xgboost.data import prepare_direction_data
from ml.direction.xgboost.test import evaluate_test
from ml.direction.xgboost.validate import validate
from ml.evaluation.direction_evaluation import print_final_report
from ml.tracking.mlflow_config import configure_tracking

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "direction"


def main():
    configure_tracking(mlflow, "direction_classification")
    s = prepare_direction_data()

    # poids = 1/fréquence de classe -> chaque classe compte autant
    w_train = compute_sample_weight("balanced", s["y_train"])

    with mlflow.start_run(run_name="xgboost_v1"):
        model = XGBClassifier(
            objective="multi:softprob",     # sorties = probabilités des 3 classes
            num_class=3,
            n_estimators=500,               # max d'arbres (early stopping coupera)
            learning_rate=0.05,             # eta : taille du pas de chaque arbre
            max_depth=5,                    # profondeur = degré d'interaction
            subsample=0.8,                  # % de lignes échantillonnées par arbre
            colsample_bytree=0.8,           # % de colonnes par arbre
            reg_lambda=1.0,                 # régularisation L2 sur les poids feuilles
            eval_metric="mlogloss",
            early_stopping_rounds=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(
            s["X_train"], s["y_train"],
            eval_set=[(s["X_val"], s["y_val"])],   # early stopping sur VAL
            sample_weight=w_train,
            verbose=False,
        )

        metrics_val  = validate(model, s["X_val"], s["y_val"])
        metrics_test = evaluate_test(model, s["X_test"], s["y_test"])

        mlflow.log_params({
            "model": "XGBoost", "n_estimators": 500, "learning_rate": 0.05,
            "max_depth": 5, "best_iteration": model.best_iteration,
            "horizon_min": HORIZON_MIN, "deadband_pct": DEADBAND_PCT,
            "n_train": len(s["y_train"]), "n_val": len(s["y_val"]),
            "n_test": len(s["y_test"]),
        })
        mlflow.log_metrics({**{f"validation_{k}": v for k, v in metrics_val.items()},
                            **{f"test_{k}": v for k, v in metrics_test.items()}})
        mlflow.log_metric("feature_importance_gain_top1",
                          float(max(model.get_booster()
                                    .get_score(importance_type="gain").values())))

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        path = ARTIFACTS / "xgboost.joblib"
        joblib.dump(model, path)
        mlflow.log_artifact(str(path))

    print_final_report(model, s["X_test"], s["y_test"])


if __name__ == "__main__":
    main()
