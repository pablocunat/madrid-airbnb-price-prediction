"""Run with python -m src.training_pipeline from the repository root."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .baseline import DistrictMedian
from .hyperparameter_tuning import PARAM_GRIDS, SCORING, search_pipeline
from .model_benchmark import FINAL, estimators
from .model_evaluation import export_pipeline, metrics, native_importance, residuals
from .preprocessing import ROOT, SEED, load_segment, make_preprocessor

BASELINE = "DistrictMedian"
log = logging.getLogger(__name__)


def build_pipeline(segment, estimator):
    return Pipeline([("pre", make_preprocessor(segment)), ("model", estimator)])


def select_model(validation, metric):
    """Choose among ML candidates using only outer-fold scores."""
    if metric == "mae":
        return min(validation, key=lambda name: validation[name]["cv_mae_eur"])
    return max(validation, key=lambda name: validation[name]["cv_r2_log"])


def train_segment(
    segment,
    output,
    data=None,
    price_cap=250,
    benchmark=False,
    gpu=False,
    *,
    tune=False,
    n_iter=15,
    metric="mae",
    eda=False,
    plots=False,
):
    x, y = load_segment(segment, data, price_cap)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    output.mkdir(parents=True, exist_ok=True)
    if eda:
        from .exploratory_analysis import describe_training

        describe_training(x_train, y_train, output, segment, plots)

    candidates = estimators(segment, benchmark, gpu)
    models = {name: build_pipeline(segment, est) for name, est in candidates.items()}
    if benchmark:
        models[BASELINE] = DistrictMedian()

    validation = {}
    fitted = {}
    for name, estimator in models.items():
        started = perf_counter()
        tuning = tune and name in PARAM_GRIDS
        log.info("%s / %s: %s", segment, name, "nested search" if tuning else "fixed")
        if tuning:
            estimator = search_pipeline(estimator, name, n_iter, metric)
        cv = cross_validate(
            estimator,
            x_train,
            y_train,
            cv=folds,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )
        estimator.fit(x_train, y_train)
        fitted[name] = estimator.best_estimator_ if tuning else estimator
        train = cv["train_r2"].mean()
        valid = cv["test_r2"].mean()
        validation[name] = {
            "train_r2_log": train,
            "cv_r2_log": valid,
            "cv_std": cv["test_r2"].std(),
            "gap": train - valid,
            "cv_mae_eur": -cv["test_mae"].mean(),
            "cv_mae_std": cv["test_mae"].std(),
            "fit_seconds": perf_counter() - started,
            "requested_device": "GPU"
            if gpu and name in {"XGBoost", "LightGBM", "CatBoost"}
            else "CPU",
            "best_params": json.dumps(estimator.best_params_, sort_keys=True)
            if tuning
            else "",
        }

    winner = select_model({name: validation[name] for name in candidates}, metric)
    log.info("%s: selected by CV %s: %s", segment, metric, winner)
    records = []
    for name, estimator in fitted.items():
        predicted = estimator.predict(x_test)
        records.append(
            {
                "source": "synthetic" if data is None else "local",
                "segment": segment,
                "model": name,
                "price_cap": price_cap,
                "n_train": len(x_train),
                "n_test": len(x_test),
                "selection_metric": metric,
                "selected": name == winner,
                **validation[name],
                **metrics(y_test, predicted),
            }
        )
        if name != BASELINE:
            importance = native_importance(estimator)
            importance.to_csv(output / f"{segment}_{name}_importance.csv", index=False)
            if plots:
                from .visualization import plot_importance

                plot_importance(importance, name, segment, output)
        if name == winner:
            errors = residuals(x_test, y_test, predicted)
            errors.groupby("district").agg(
                n=("error_eur", "size"),
                mae_eur=("error_eur", "mean"),
                bias_eur=("residual_eur", "mean"),
            ).to_csv(output / f"{segment}_district_errors.csv")
            log.info(
                "%s: median absolute error %.2f EUR, p90 %.2f EUR",
                segment,
                errors.error_eur.median(),
                errors.error_eur.quantile(0.9),
            )
            if plots:
                from .visualization import plot_errors

                plot_errors(errors, name, segment, output)

    # Export the TFM architecture even when a different estimator wins this run.
    export_pipeline(fitted[FINAL[segment]], segment, x_test, output)
    if plots:
        from .visualization import plot_comparison

        plot_comparison(pd.DataFrame(records), segment, output)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Preprocessed CSV. Default: synthetic data."
    )
    parser.add_argument("--segment", choices=[*FINAL, "both"], default="both")
    parser.add_argument(
        "--price-cap", type=int, default=250, help="Fixed upper limit in EUR"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compare five models and the district median",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Requires compatible boosting libraries and drivers",
    )
    parser.add_argument(
        "--tune", action="store_true", help="Run nested RandomizedSearchCV"
    )
    parser.add_argument(
        "--n-iter", type=int, default=15, help="Random configurations per search"
    )
    parser.add_argument(
        "--metric", choices=["mae", "r2"], default="mae", help="Selection criterion"
    )
    parser.add_argument(
        "--eda", action="store_true", help="Training-set summaries and correlations"
    )
    parser.add_argument("--plots", action="store_true", help="Save PNG reports")
    args = parser.parse_args()
    if args.n_iter < 1:
        parser.error("--n-iter must be positive")
    output = ROOT / "artifacts" / ("local" if args.data else "synthetic")
    if args.tune:
        output = output / "tuned"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / "log.txt", mode="w", encoding="utf-8"),
        ],
    )
    if args.data is None:
        log.info("SYNTHETIC EXAMPLE - these scores are not TFM results.")
    if args.tune:
        log.info(
            "Nested CV: 5 outer folds, 5 inner folds, %d candidates per search",
            args.n_iter,
        )
    records = []
    for segment in FINAL if args.segment == "both" else [args.segment]:
        records.extend(
            train_segment(
                segment,
                output,
                args.data,
                args.price_cap,
                args.benchmark,
                args.gpu,
                tune=args.tune,
                n_iter=args.n_iter,
                metric=args.metric,
                eda=args.eda,
                plots=args.plots,
            )
        )
    report = pd.DataFrame(records)
    report.to_csv(output / "metrics.csv", index=False)
    log.info("%s", report.round(3).to_string(index=False))
    log.info("Output: %s", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
