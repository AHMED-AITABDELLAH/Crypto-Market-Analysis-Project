"""
Tâche 3 — HAR (Heterogeneous Autoregressive, Corsi 2009) : baseline LINÉAIRE.
Le futur log-RV = combinaison des RV passées à 3 horizons (5/15/60 min) =
composantes courte/moyenne/longue du marché. OLS SANS scaler : les
coefficients restent interprétables (b3 proche de 1 = forte persistance).
"""
import joblib
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

from ml.config import VOL_HORIZON_MIN, EPS_LOG
from ml.data.load_data import load_market_features
from ml.data.prepare_data import clean_dataset
from ml.volatility.prepare_dataset import make_volatility_dataset, HAR_FEATURES
from ml.volatility.evaluate import evaluate_regressor, print_final_report

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "volatility"


def har_features(X: pd.DataFrame) -> pd.DataFrame:
    return np.log(X[HAR_FEATURES] + EPS_LOG)


def main():
    mlflow.set_experiment("volatility_prediction")
    df = clean_dataset(load_market_features())
    s = make_volatility_dataset(df)

    with mlflow.start_run(run_name=f"har_linear_h{VOL_HORIZON_MIN}"):
        model = LinearRegression()
        model.fit(har_features(s["X_train"]), s["y_train"])

        m_val  = evaluate_regressor(s["y_val"],  model.predict(har_features(s["X_val"])),  s["rv_val"])
        m_test = evaluate_regressor(s["y_test"], model.predict(har_features(s["X_test"])), s["rv_test"])

        mlflow.log_params({"model": "HAR_LinearRegression",
                           "horizon_min": VOL_HORIZON_MIN, "features": HAR_FEATURES,
                           "n_train": len(s["y_train"])})
        mlflow.log_metrics({**{f"val_{k}": v for k, v in m_val.items()},
                            **{f"test_{k}": v for k, v in m_test.items()}})

        coef = pd.DataFrame({"coef": model.coef_}, index=HAR_FEATURES)
        coef.loc["intercept", "coef"] = model.intercept_
        print("\nCoefficients HAR (persistance multi-horizons) :")
        print(coef.to_string())

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        p1, p2 = ARTIFACTS / "har_linear.joblib", ARTIFACTS / "har_coefficients.csv"
        joblib.dump(model, p1)
        coef.to_csv(p2)
        mlflow.log_artifact(str(p1))
        mlflow.log_artifact(str(p2))

    print_final_report(m_test)


if __name__ == "__main__":
    main()