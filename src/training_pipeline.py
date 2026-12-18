"""Run with python -m src.training_pipeline from the repository root."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .model_benchmark import FINAL, estimators
from .model_evaluation import export_pipeline, metrics
from .preprocessing import ROOT, SEED, load_segment, make_preprocessor


def build_pipeline(segment, estimator):
    return Pipeline([("pre", make_preprocessor(segment)), ("model", estimator)])


def train_segment(
    segment, output, data=None, price_cap=250, benchmark=False, gpu=False
):
    x, y = load_segment(segment, data, price_cap)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    records = []
    for name, estimator in estimators(segment, benchmark, gpu).items():
        pipe = build_pipeline(segment, estimator)
        # Each fold fits its own scaler on the training partition only.
        cv = cross_validate(
            pipe,
            x_train,
            y_train,
            cv=folds,
            scoring="r2",
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )
        pipe.fit(x_train, y_train)
        scores = metrics(cv, y_test, pipe.predict(x_test))
        records.append(
            {
                "source": "synthetic" if data is None else "local",
                "segment": segment,
                "model": name,
                "price_cap": price_cap,
                "n_train": len(x_train),
                "n_test": len(x_test),
                **scores,
            }
        )
        # Keep the original TFM choices; never select a model by its test score.
        if name == FINAL[segment]:
            export_pipeline(pipe, segment, x_test, output)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Local preprocessed CSV. Default: synthetic data."
    )
    parser.add_argument("--segment", choices=[*FINAL, "both"], default="both")
    parser.add_argument(
        "--price-cap", type=int, default=250, help="Fixed upper limit in EUR"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Compare all five estimators"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Requires supported GPU builds and drivers"
    )
    args = parser.parse_args()
    output = ROOT / "artifacts" / ("local" if args.data else "synthetic")
    if args.data is None:
        print("SYNTHETIC EXAMPLE — these scores are not TFM results.")
    records = []
    for segment in FINAL if args.segment == "both" else [args.segment]:
        records.extend(
            train_segment(
                segment, output, args.data, args.price_cap, args.benchmark, args.gpu
            )
        )
    report = pd.DataFrame(records)
    report.to_csv(output / "metrics.csv", index=False)
    print(report.round(3).to_string(index=False))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
