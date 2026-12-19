"""Evaluate log-price predictions and export the selected trees without pickle."""

import json

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from .baseline import districts


def metrics(y_test, predicted_log):
    actual, predicted = np.expm1(y_test), np.expm1(predicted_log)
    return {
        "test_r2_log": r2_score(y_test, predicted_log),
        "mae_eur": mean_absolute_error(actual, predicted),
        "rmse_eur": root_mean_squared_error(actual, predicted),
        "mape_pct": mean_absolute_percentage_error(actual, predicted) * 100,
    }


def export_pipeline(pipe, segment, x_test, destination):
    destination.mkdir(parents=True, exist_ok=True)
    pre, tree = pipe["pre"], pipe["model"]
    scaler = pre.named_transformers_["num"]
    meta = {
        "feature_cols": pre.get_feature_names_out().tolist(),
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    transformed = pre.transform(x_test)
    if segment == "entire":
        tree.save_model(str(destination / "entire.cbm"))
        contributions = tree.get_feature_importance(
            Pool(transformed), type="ShapValues", thread_count=4
        )
    else:
        tree.booster_.save_model(str(destination / "private.txt"))
        contributions = tree.booster_.predict(
            transformed, pred_contrib=True, num_threads=4
        )
    (destination / f"{segment}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    # Last column is the base value, not a feature. Only publish aggregates.
    ranking = pd.DataFrame(
        {
            "feature": meta["feature_cols"],
            "mean_abs_shap": np.abs(contributions[:, :-1]).mean(axis=0),
        }
    )
    ranking.sort_values("mean_abs_shap", ascending=False).to_csv(
        destination / f"{segment}_shap.csv", index=False
    )


def residuals(x, y_log, predicted_log):
    predicted = np.expm1(predicted_log)
    error = np.expm1(y_log) - predicted
    return pd.DataFrame(
        {
            "district": districts(x),
            "predicted_eur": predicted,
            "residual_eur": error,
            "error_eur": error.abs(),
        }
    )


def native_importance(pipe):
    tree = pipe["model"]
    names = pipe["pre"].get_feature_names_out()
    if hasattr(tree, "coef_"):
        raw = np.abs(tree.coef_)
        method = "absolute coefficient"
    else:
        raw = tree.feature_importances_
        method = (
            getattr(tree, "importance_type", None)
            or {
                "CatBoostRegressor": "prediction value change",
                "XGBRegressor": "gain",
                "RandomForestRegressor": "impurity decrease",
            }[type(tree).__name__]
        )
    total = raw.sum()
    return pd.DataFrame(
        {
            "feature": names,
            "share": raw / total if total else raw,
            "method": method,
        }
    ).sort_values("share", ascending=False)
