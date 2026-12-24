"""Train/register a Gaussian Mixture market regime candidate."""

from __future__ import annotations

import argparse
import json
import os

from sklearn.mixture import GaussianMixture

from ml.common.market_data import load_training_frames
from ml.models.regime.data import build_regime_features
from ml.models.regime.training import RegimeCandidate, train_regime_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", help="Optional comma-separated symbols, for example BTCUSDT")
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    parser.add_argument("--candidate-components", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])
    parser.add_argument("--covariance-type", choices=["full", "tied", "diag", "spherical"], default="full")
    parser.add_argument("--n-init", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--reg-covar", type=float, default=1e-6)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if not args.tracking_uri:
        parser.error("set MLFLOW_TRACKING_URI or pass --tracking-uri")
    symbols = [part.strip().upper() for part in args.symbols.split(",") if part.strip()] if args.symbols else None
    features, _ = load_training_frames(symbols=symbols)
    data = build_regime_features(features)
    candidate = RegimeCandidate(
        algorithm="gaussian_mixture",
        model_name="gaussian_mixture_market_regime",
        experiment_name="crypto-market-regime",
        run_name="market-regime-gaussian-mixture",
        estimator_factory=lambda count: GaussianMixture(
            n_components=count,
            covariance_type=args.covariance_type,
            n_init=args.n_init,
            max_iter=args.max_iter,
            reg_covar=args.reg_covar,
            random_state=args.random_state,
        ),
        extra_parameters={
            "covariance_type": args.covariance_type,
            "n_init": args.n_init,
            "max_iter": args.max_iter,
            "reg_covar": args.reg_covar,
            "random_state": args.random_state,
            "candidate_component_counts": json.dumps(args.candidate_components),
        },
    )
    result = train_regime_candidate(
        data,
        tracking_uri=args.tracking_uri,
        candidate=candidate,
        candidate_counts=tuple(args.candidate_components),
        random_state=args.random_state,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
