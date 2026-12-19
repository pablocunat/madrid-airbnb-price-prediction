"""Original TFM search spaces and nested evaluation in euros or log R²."""

import numpy as np
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV

from .preprocessing import SEED

PARAM_GRIDS = {
    "XGBoost": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [4, 5, 6, 7],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9],
        "model__colsample_bytree": [0.7, 0.8, 0.9],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__reg_lambda": [0, 1, 2, 5],
        "model__reg_alpha": [0, 0.5, 1],
    },
    "RandomForest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [8, 12, None],
        "model__min_samples_leaf": [1, 5, 10],
        "model__max_features": ["sqrt", "log2", None],
    },
    "LightGBM": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [-1, 5, 6, 7, 8],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 50, 63],
        "model__min_child_samples": [5, 10, 20, 30],
        "model__reg_lambda": [0, 0.5, 1, 2],
        "model__reg_alpha": [0, 0.25, 0.5],
    },
    "CatBoost": {
        "model__iterations": [200, 300, 500],
        "model__depth": [4, 5, 6, 7],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__l2_leaf_reg": [0, 1, 3, 5, 10],
    },
}


def euro_mae(actual_log, predicted_log):
    return mean_absolute_error(np.expm1(actual_log), np.expm1(predicted_log))


SCORING = {
    "mae": make_scorer(euro_mae, greater_is_better=False),
    "r2": "r2",
}


def search_pipeline(pipe, name, n_iter, metric):
    """Fit inside each outer split, then repeat on the whole training set."""
    return RandomizedSearchCV(
        pipe,
        PARAM_GRIDS[name],
        n_iter=n_iter,
        scoring=SCORING[metric],
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED + 1),
        random_state=SEED,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
