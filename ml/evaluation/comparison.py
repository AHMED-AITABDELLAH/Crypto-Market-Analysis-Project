"""
Comparaison FINALE des modèles — la dernière étape avant le rapport.

Principe : un critère de sélection PAR TÂCHE, défini à l'avance :
  direction  -> test_macro_f1  (max)   [métrique principale du plan]
  volatility -> test_qlike     (min)   [QLIKE plus petit = meilleur]
  regime     -> silhouette     (max)   [+ stabilité ARI affichée]

Sortie : un CSV de comparaison par tâche + best_models.csv (les champions).
Exécution : python -m ml.evaluation.comparison   (depuis la racine)
"""
import mlflow
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "comparison"

TASKS = {
    "direction_classification": {
        "primary": "metrics.test_macro_f1", "higher_is_better": True,
        "cols": ["params.model", "metrics.test_macro_f1", "metrics.test_accuracy",
                 "metrics.test_precision_macro", "metrics.test_recall_macro",
                 "metrics.test_roc_auc_macro_ovr", "metrics.test_log_loss"],
    },
    "volatility_prediction": {
        "primary": "metrics.test_qlike", "higher_is_better": False,   # min !
        "cols": ["params.model", "metrics.test_qlike", "metrics.test_rmse_log",
                 "metrics.test_mae_log", "metrics.test_r2_log"],
    },
    "market_regime": {
        "primary": "metrics.silhouette", "higher_is_better": True,
        "cols": ["params.model", "params.k", "metrics.silhouette",
                 "metrics.davies_bouldin", "metrics.calinski_harabasz",
                 "metrics.stability_ari", "metrics.coherence_ari",
                 "metrics.test_silhouette"],
    },
}


def compare_task(exp_name: str, cfg: dict) -> pd.DataFrame | None:
    exp = mlflow.get_experiment_by_name(exp_name)
    if exp is None:
        print(f"[warn] expérience absente : {exp_name}")
        return None
    runs = mlflow.search_runs([exp.experiment_id])
    primary = cfg["primary"]
    if primary not in runs.columns:
        print(f"[warn] {primary} absent des runs de {exp_name}")
        return None

    df = runs[(runs["status"] == "FINISHED") & runs[primary].notna()].copy()
    if df.empty:
        print(f"[warn] aucun run fini avec {primary} pour {exp_name}")
        return None

    keep = [c for c in ["run_id", "tags.mlflow.runName"] + cfg["cols"] if c in df.columns]
    table = df[keep].sort_values(primary, ascending=not cfg["higher_is_better"])
    table.columns = [c.replace("metrics.", "").replace("params.", "")
                     .replace("tags.mlflow.", "") for c in keep]

    print(f"\n===== {exp_name} — classement par {primary.replace('metrics.', '')} =====")
    print(table.to_string(index=False))
    return df[keep].sort_values(primary, ascending=not cfg["higher_is_better"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recap = []
    for exp_name, cfg in TASKS.items():
        table = compare_task(exp_name, cfg)
        if table is None:
            continue
        # CSV propre (colonnes renommées) pour le rapport
        display = table.copy()
        display.columns = [c.replace("metrics.", "").replace("params.", "")
                           .replace("tags.mlflow.", "") for c in table.columns]
        display.to_csv(OUT / f"{exp_name}_comparison.csv", index=False)

        best = table.iloc[0]
        recap.append({
            "task": exp_name,
            "best_model": best.get("params.model", "?"),
            "run_name": best["tags.mlflow.runName"],
            "run_id": best["run_id"],
            "primary_metric": cfg["primary"].replace("metrics.", ""),
            "value": float(best[cfg["primary"]]),
        })

    recap_df = pd.DataFrame(recap)
    recap_df.to_csv(OUT / "best_models.csv", index=False)
    print("\n================ CHAMPIONS PAR TÂCHE ================")
    print(recap_df.to_string(index=False))
    print(f"\nCSV écrits dans {OUT}")


if __name__ == "__main__":
    main()