"""Shared chronological MLflow workflow for KMeans and Gaussian Mixture."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.common.model_registry import registered_version_from_info
from ml.features.feature_engineering import FEATURE_SET_VERSION
from ml.models.regime.data import REGIME_FEATURES, split_regime_dataset
from ml.models.regime.evaluation import cluster_profile, clustering_metrics, coherence_ari


@dataclass(frozen=True)
class RegimeCandidate:
    algorithm: str
    model_name: str
    experiment_name: str
    run_name: str
    estimator_factory: Callable[[int], object]
    extra_parameters: dict[str, object] = field(default_factory=dict)


def _pipeline(factory: Callable[[int], object], count: int) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("cluster", factory(count))])


def train_regime_candidate(
    features: pd.DataFrame,
    *,
    tracking_uri: str,
    candidate: RegimeCandidate,
    candidate_counts: tuple[int, ...],
    random_state: int,
) -> dict:
    """Select cluster count on validation; evaluate the chosen fit on test once."""
    if not tracking_uri.strip():
        raise ValueError("an MLflow tracking URI is required")
    if not candidate_counts or any(value < 2 for value in candidate_counts):
        raise ValueError("candidate cluster counts must contain values of at least two")
    dataset = features
    train, validation, test, train_cutoff, test_cutoff = split_regime_dataset(dataset)
    train_x = train.loc[:, REGIME_FEATURES].to_numpy(dtype=float)
    validation_x = validation.loc[:, REGIME_FEATURES].to_numpy(dtype=float)
    test_x = test.loc[:, REGIME_FEATURES].to_numpy(dtype=float)
    if max(candidate_counts) >= len(train_x):
        raise ValueError("candidate cluster count must be less than the training row count")

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(candidate.experiment_name)
    with mlflow.start_run(run_name=candidate.run_name):
        choices: list[tuple[float, int, Pipeline, dict[str, float]]] = []
        for count in candidate_counts:
            model = _pipeline(candidate.estimator_factory, count)
            model.fit(train_x)
            validation_labels = model.predict(validation_x)
            validation_scaled = model.named_steps["scale"].transform(validation_x)
            metrics = clustering_metrics(validation_scaled, validation_labels, random_state=random_state)
            choices.append((metrics["silhouette"], count, model, metrics))
            mlflow.log_metrics({f"candidate_{count}_validation_{key}": value for key, value in metrics.items()})

        _, selected_count, model, validation_metrics = max(choices, key=lambda item: item[0])
        test_labels = model.predict(test_x)
        test_scaled = model.named_steps["scale"].transform(test_x)
        test_metrics = clustering_metrics(test_scaled, test_labels, random_state=random_state)
        test_metrics["coherence_ari_reference_only"] = coherence_ari(
            test.loc[:, REGIME_FEATURES], test_labels
        )

        half = len(train_x) // 2
        first = _pipeline(candidate.estimator_factory, selected_count).fit(train_x[:half])
        second = _pipeline(candidate.estimator_factory, selected_count).fit(train_x[half:])
        stability = float(adjusted_rand_score(first.predict(train_x), second.predict(train_x))) if half else 0.0
        profile = cluster_profile(train.loc[:, REGIME_FEATURES], model.predict(train_x))
        median_return = float(profile["regime_return"].median())
        median_volatility = float(profile["regime_vol"].median())
        cluster_names = {
            str(cluster): ("bull" if row["regime_return"] >= median_return else "bear")
            + ("_highvol" if row["regime_vol"] >= median_volatility else "_lowvol")
            for cluster, row in profile.iterrows()
        }
        parameters = {
            "model_name": candidate.model_name,
            "model_family": candidate.algorithm,
            "feature_set_version": FEATURE_SET_VERSION,
            "features": json.dumps(REGIME_FEATURES),
            "selected_cluster_count": selected_count,
            "candidate_cluster_counts": json.dumps(candidate_counts),
            "random_state": random_state,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_cutoff": train_cutoff.isoformat(),
            "validation_test_cutoff": test_cutoff.isoformat(),
            **candidate.extra_parameters,
        }
        mlflow.log_params(parameters)
        mlflow.log_metrics({f"validation_{key}": value for key, value in validation_metrics.items()})
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_metric("train_stability_ari", stability)
        mlflow.set_tags({"task": "market_regime", "model_family": candidate.algorithm, "coherence_metric_is_ground_truth": "false"})
        mlflow.log_dict(
            {
                **parameters,
                "stability_ari_train_halves": stability,
                "cluster_names": cluster_names,
                "training_cluster_profiles": profile.reset_index().to_dict(orient="records"),
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
                "coherence_warning": "reference labels are circular rule diagnostics, not ground truth",
            },
            "metadata/regime_model_metadata.json",
        )
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name=f"{candidate.algorithm}_regime_model",
            registered_model_name=candidate.model_name,
            input_example=train.loc[:, REGIME_FEATURES].head(5),
        )
        run_id = mlflow.active_run().info.run_id
        version = registered_version_from_info(mlflow, candidate.model_name, info)
        return {
            "model_name": candidate.model_name,
            "mlflow_run_id": run_id,
            "registered_model_version": version,
            "model_uri": info.model_uri,
            "selected_cluster_count": selected_count,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "stability_ari_train_halves": stability,
            "parameters": parameters,
        }
