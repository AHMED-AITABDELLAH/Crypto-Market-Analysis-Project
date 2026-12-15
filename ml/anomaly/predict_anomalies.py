"""
ml/anomaly/predict_anomalies.py
===============================
Remplit gold.market_anomalies avec les alertes du modèle Isolation Forest.

Principe (DataOps) :
  - CE SCRIPT N'ENTRAÎNE RIEN. Il charge le modèle (et le seuil) d'un run
    MLflow déjà tracké, rejoue EXACTEMENT le même dataset (prepare_dataset
    est déterministe : même split chronologique), score toutes les minutes
    et écrit les alertes dans la table de sortie.
  - Traçabilité : chaque ligne porte model_version = run_id MLflow -> chaque
    anomalie de la table est reliée au run exact qui l'a produite.
  - Idempotence : DELETE des anciennes lignes du modèle + INSERT dans une
    seule transaction. Relancer = même résultat, jamais de doublons.

Usage :
    python -m ml.anomaly.predict_anomalies                 # dernier run FINISHED
    python -m ml.anomaly.predict_anomalies --run-id b65533f4c6344f20bbb394814d5d3f30
"""

import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

import mlflow
import mlflow.sklearn

from ml import config
from ml.data.load_data import load_market_features
from ml.anomaly.prepare_dataset import (
    make_anomaly_dataset_unsupervised,
    ANOMALY_FEATURES,
)

EXPERIMENT_NAME = "anomaly_detection"
MODEL_NAME = "isolation_forest"
SKOPS_TRUSTED = ["sklearn.tree._tree.Tree"]   # type interne des arbres sklearn (notre modèle)


def _db_params() -> dict:
    """Connexion reprise de ml/config.py. getattr(..., défaut) = tolérant aux
    noms d'attributs ; si ta config utilise d'autres noms, ajuste ICI seulement."""
    return {
        "host": getattr(config, "DB_HOST", "localhost"),
        "port": getattr(config, "DB_PORT", 5432),
        "dbname": getattr(config, "DB_NAME", getattr(config, "DB_DATABASE", "crypto_market")),
        "user": getattr(config, "DB_USER", "crypto_user"),
        "password": getattr(config, "DB_PASSWORD", getattr(config, "DB_PASS", "")),
    }


def resolve_run_id(explicit: str | None) -> str:
    """Run demandé explicitement, sinon le dernier run FINISHED de l'expérience."""
    if explicit:
        print(f"[run] run demandé explicitement : {explicit}")
        return explicit
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        raise RuntimeError(
            f"Expérience '{EXPERIMENT_NAME}' introuvable : lance d'abord "
            "python -m ml.anomaly.train_isolation_forest"
        )
    runs = mlflow.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("Aucun run FINISHED : lance d'abord l'entraînement.")
    run_id = runs.iloc[0]["run_id"]
    print(f"[run] dernier run FINISHED sélectionné : {run_id}")
    return run_id


def load_tracked_model(run_id: str):
    """Charge le modèle sauvegardé par le run MLflow. Aucun entraînement ici."""
    uri = f"runs:/{run_id}/model"
    try:
        return mlflow.sklearn.load_model(uri)
    except Exception as exc:
        # Certaines versions de MLflow/skops appliquent l'audit de sécurité AUSSI
        # au chargement. On charge alors le fichier skops directement, avec les
        # mêmes types de confiance qu'à la sauvegarde (c'est notre propre modèle).
        print(f"[mlflow] load_model a échoué ({type(exc).__name__}) -> chargement skops direct")
        import skops.io as skops_io

        local_dir = mlflow.artifacts.download_artifacts(artifact_uri=uri)
        return skops_io.load(os.path.join(local_dir, "model.pkl"), trusted=SKOPS_TRUSTED)


def main() -> None:
    parser = argparse.ArgumentParser(description="Écrit les alertes IF dans gold.market_anomalies")
    parser.add_argument("--run-id", default=None, help="run MLflow (défaut : dernier FINISHED)")
    args = parser.parse_args()

    # 0) Run tracké -> modèle + seuil (source de vérité = le run, pas un recalcul)
    run_id = resolve_run_id(args.run_id)
    run = mlflow.get_run(run_id)
    thr_raw = run.data.params.get("score_threshold")
    if thr_raw is None:
        raise RuntimeError("Ce run n'a pas de paramètre 'score_threshold' : choisis un run complet.")
    thr = float(thr_raw)
    print(f"[run] statut={run.info.status} | seuil du run = {thr:.6g}")
    model = load_tracked_model(run_id)

    # 1) Même dataset que le run (déterministe) -> mêmes X, mêmes minutes
    df = load_market_features()
    ds = make_anomaly_dataset_unsupervised(df)

    meta = {
        "symbol": df["symbol"].iloc[0],
        "interval": df["interval"].iloc[0],
        "feature_set_version": df["feature_set_version"].iloc[0],
        "run_id": run_id,
    }
    print(f"[meta] symbol={meta['symbol']} | interval={meta['interval']} "
          f"| feature_set_version={meta['feature_set_version']}")

    # 2) Score de toutes les périodes + construction des lignes d'alerte
    now = datetime.now(timezone.utc)
    rows: list[tuple] = []
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        d = ds[split]
        scores = -model.decision_function(d["X"])
        idx = np.where(scores > thr)[0]
        counts[split] = int(len(idx))
        print(f"[score] {split:>5} : {len(idx):,} alertes (score > {thr:.6g})")
        if len(idx) == 0:
            continue
        feats = pd.DataFrame(d["X"], columns=ANOMALY_FEATURES)
        times = d["times"].iloc[idx].tolist()          # Timestamps tz-aware
        sc = scores[idx]
        ret = feats["return_1m"].to_numpy()[idx]
        rng = feats["high_low_range"].to_numpy()[idx]
        vz = feats["volume_zscore"].to_numpy()[idx]
        for t, s, r, g, z in zip(times, sc, ret, rng, vz):
            # 'reason' = explication lisible : sert au contrôle humain et à Power BI
            reason = (
                f"IF score>{thr:.4g} | split={split} | ret_1m={r:+.3%} | "
                f"range={g:.3%} | vol_z={z:+.2f}"
            )
            rows.append((
                meta["symbol"],
                meta["interval"],
                t.to_pydatetime(),                      # timestamptz (FK -> market_features)
                meta["feature_set_version"],
                MODEL_NAME,
                meta["run_id"],                         # traçabilité : run MLflow exact
                float(s),
                reason,
                now,
            ))

    if not rows:
        raise RuntimeError("Aucune alerte détectée : rien à écrire.")

    # 3) Écriture transactionnelle : purge du modèle + INSERT (aucun doublon possible)
    sql_insert = """
        INSERT INTO gold.market_anomalies
            (symbol, "interval", open_time, feature_set_version,
             model_name, model_version, anomaly_score, reason, detected_at)
        VALUES %s
    """
    conn = psycopg2.connect(**_db_params())
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM gold.market_anomalies WHERE model_name = %s",
                    (MODEL_NAME,),
                )
                print("[bdd] anciennes lignes du modèle supprimées")
                execute_values(cur, sql_insert, rows, page_size=1000)
        print(f"[bdd] COMMIT : {len(rows):,} lignes écrites dans gold.market_anomalies "
              f"(train={counts.get('train', 0):,}, val={counts.get('val', 0):,}, "
              f"test={counts.get('test', 0):,})")
    finally:
        conn.close()

    # 4) Aperçu des 5 plus gros scores écrits
    print("\nAperçu (5 plus gros scores écrits) :")
    for r in sorted(rows, key=lambda x: x[6], reverse=True)[:5]:
        print(f"  score={r[6]:.5f} | {r[2]} | {r[7]}")


if __name__ == "__main__":
    main()