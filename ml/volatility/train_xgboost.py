"""
Tâche 3 — XGBRegressor sur TOUTES les features stationnaires (sans scaler,
les arbres sont invariants d'échelle). Early stopping sur VALIDATION.
Le gain attendu vs HAR vient des interactions non linéaires (ex. vol basse
+ volume élevé). Compare systématiquement les 4 métriques avec train_har.
"""
import joblib
import mlflow
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor

from ml.config import VOL_HORIZON_MIN, RANDOM_STATE
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.volatility.prepare_dataset import make_volatility_dataset
from ml.volatility.evaluate import evaluate_regressor, print_final_report

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "volatility"


def main():
    mlflow.set_experiment("volatility_prediction")
    df = clean_dataset(load_market_features())
    s = make_volatility_dataset(df)

    with mlflow.start_run(run_name=f"xgboost_regressor_h{VOL_HORIZON_MIN}"):
        model = XGBRegressor(
            objective="reg:squarederror",   # MSE sur le log-RV
            n_estimators=600,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            early_stopping_rounds=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(s["X_train"], s["y_train"],
                  eval_set=[(s["X_val"], s["y_val"])], verbose=False)

        m_val  = evaluate_regressor(s["y_val"],  model.predict(s["X_val"]),  s["rv_val"])
        m_test = evaluate_regressor(s["y_test"], model.predict(s["X_test"]), s["rv_test"])

        mlflow.log_params({"model": "XGBRegressor", "horizon_min": VOL_HORIZON_MIN,
                           "best_iteration": model.best_iteration,
                           "n_train": len(s["y_train"])})
        mlflow.log_metrics({**{f"val_{k}": v for k, v in m_val.items()},
                            **{f"test_{k}": v for k, v in m_test.items()}})

        imp = (pd.Series(model.get_booster().get_score(importance_type="gain"))
               .sort_values(ascending=False).head(10))
        print("\nTop 10 features (gain) :")
        print(imp.to_string())

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        p = ARTIFACTS / "xgboost_vol.joblib"
        joblib.dump(model, p)
        mlflow.log_artifact(str(p))

    print_final_report(m_test)


if __name__ == "__main__":
    main()