"""TFM model configurations by room type, with CPU defaults."""

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .preprocessing import SEED

FINAL = {"entire": "CatBoost", "private": "LightGBM"}


def estimators(segment, benchmark=False, gpu=False):
    private = segment == "private"
    cat = CatBoostRegressor(
        iterations=250 if private else 600,
        depth=4 if private else 6,
        learning_rate=0.05 if private else 0.03,
        l2_leaf_reg=10 if private else 5,
        task_type="GPU" if gpu else "CPU",
        thread_count=4,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    lgb = LGBMRegressor(
        n_estimators=400 if private else 300,
        max_depth=4 if private else 5,
        learning_rate=0.03 if private else 0.05,
        num_leaves=10 if private else 31,
        min_child_samples=70 if private else 20,
        reg_lambda=8 if private else 5,
        reg_alpha=1 if private else 0.5,
        subsample=0.8 if private else 1.0,
        colsample_bytree=0.8 if private else 1.0,
        random_state=SEED,
        device="gpu" if gpu else "cpu",
        n_jobs=4,
        verbosity=-1,
    )
    models = {"CatBoost": cat, "LightGBM": lgb}
    if not benchmark:
        name = FINAL[segment]
        return {name: models[name]}

    from xgboost import XGBRegressor

    models.update(
        LinearRegression=LinearRegression(),
        RandomForest=RandomForestRegressor(
            n_estimators=200,
            max_depth=6 if private else 10,
            min_samples_leaf=20 if private else 5,
            n_jobs=4,
            random_state=SEED,
        ),
        XGBoost=XGBRegressor(
            n_estimators=300 if private else 250,
            max_depth=3 if private else 5,
            learning_rate=0.05,
            subsample=0.85 if private else 0.8,
            colsample_bytree=0.85 if private else 0.8,
            min_child_weight=12 if private else 5,
            reg_lambda=8 if private else 3,
            reg_alpha=2 if private else 1,
            gamma=0.5 if private else 0,
            objective="reg:squarederror",
            random_state=SEED,
            tree_method="hist",
            device="cuda" if gpu else "cpu",
            n_jobs=4,
            verbosity=0,
        ),
    )
    return models
