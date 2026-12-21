"""Compare prediction candidates using their validation metrics."""
import mlflow
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "comparison"

TASKS = {
    "direction_classification": {
        "primary": "metrics.validation_macro_f1", "higher_is_better": True,
        "cols": ["params.model", "metrics.validation_macro_f1", "metrics.validation_accuracy",
                 "metrics.validation_precision_macro", "metrics.validation_recall_macro",
                 "metrics.validation_roc_auc_macro_ovr", "metrics.validation_log_loss"],
    },
    "market_regime": {
        "primary": "metrics.validation_silhouette", "higher_is_better": True,
        "cols": ["params.model", "params.k", "metrics.validation_silhouette",
                 "metrics.validation_davies_bouldin",
                 "metrics.validation_calinski_harabasz",
                 "metrics.stability_ari", "metrics.coherence_ari",
                 "metrics.test_silhouette"],
    },
    "volatility_prediction": {
        "experiment": "crypto-volatility-regression-xgboost-15m",
        "primary": "metrics.validation_xgb_mae", "higher_is_better": False,
        "model_parameter": "params.model_name",
        "cols": ["params.model_name", "metrics.validation_xgb_mae",
                 "metrics.validation_xgb_rmse", "metrics.validation_xgb_r2",
                 "metrics.validation_persistence_mae",
                 "metrics.validation_persistence_rmse",
                 "metrics.validation_persistence_r2"],
    },
}


def compare_task(exp_name: str, cfg: dict) -> pd.DataFrame | None:
    exp = mlflow.get_experiment_by_name(exp_name)
    if exp is None:
        print(f"[warn] experiment missing: {exp_name}")
        return None
    runs = mlflow.search_runs([exp.experiment_id])
    primary = cfg["primary"]
    if primary not in runs.columns:
        print(f"[warn] {primary} missing from runs in {exp_name}")
        return None

    df = runs[(runs["status"] == "FINISHED") & runs[primary].notna()].copy()
    if df.empty:
        print(f"[warn] no finished runs with {primary} in {exp_name}")
        return None

    keep = [c for c in ["run_id", "tags.mlflow.runName"] + cfg["cols"] if c in df.columns]
    table = df[keep].sort_values(primary, ascending=not cfg["higher_is_better"])
    table.columns = [c.replace("metrics.", "").replace("params.", "")
                     .replace("tags.mlflow.", "") for c in keep]

    print(f"\n===== {exp_name} - ranked by {primary.replace('metrics.', '')} =====")
    print(table.to_string(index=False))
    return df[keep].sort_values(primary, ascending=not cfg["higher_is_better"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recap = []
    for task_name, cfg in TASKS.items():
        exp_name = cfg.get("experiment", task_name)
        table = compare_task(exp_name, cfg)
        if table is None:
            continue
        # Write readable column names for the comparison report.
        display = table.copy()
        display.columns = [c.replace("metrics.", "").replace("params.", "")
                           .replace("tags.mlflow.", "") for c in table.columns]
        display.to_csv(OUT / f"{exp_name}_comparison.csv", index=False)

        best = table.iloc[0]
        recap.append({
            "task": task_name,
            "best_model": best.get(cfg.get("model_parameter", "params.model"), "?"),
            "run_name": best["tags.mlflow.runName"],
            "run_id": best["run_id"],
            "primary_metric": cfg["primary"].replace("metrics.", ""),
            "value": float(best[cfg["primary"]]),
        })

    recap_df = pd.DataFrame(recap)
    recap_df.to_csv(OUT / "best_models.csv", index=False)
    print("\n================ BEST CANDIDATES BY TASK ================")
    print(recap_df.to_string(index=False))
    print(f"\nCSV files written to {OUT}")


if __name__ == "__main__":
    main()

