import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from src import training_pipeline as training  # noqa: E402
from src.baseline import PREFIX, DistrictMedian, districts  # noqa: E402
from src.hyperparameter_tuning import PARAM_GRIDS, euro_mae  # noqa: E402


def test_district_median_uses_euros_and_training_only():
    x = pd.DataFrame(
        {PREFIX + "Barajas": [0, 0, 1, 0], PREFIX + "Centro": [0, 0, 0, 1]},
        index=[8, 2, 17, 7],
    )
    assert districts(x).tolist() == ["Arganzuela", "Arganzuela", "Barajas", "Centro"]
    model = DistrictMedian().fit(x.iloc[:3], np.log1p([10, 90, 100]))
    # Centro is absent in training, so its forecast is the global training median.
    np.testing.assert_allclose(np.expm1(model.predict(x)), [50, 50, 100, 90])
    with pytest.raises(ValueError, match="district"):
        districts(x + 1)


def test_scoring_and_selection():
    assert euro_mae(np.log1p([10, 40]), np.log1p([18, 30])) == pytest.approx(9)
    validation = {
        "a": {"cv_mae_eur": 10, "cv_r2_log": 0.3},
        "b": {"cv_mae_eur": 12, "cv_r2_log": 0.4},
    }
    assert training.select_model(validation, "mae") == "a"
    assert training.select_model(validation, "r2") == "b"


def test_nested_search_and_diagnostics(tmp_path, monkeypatch):
    from catboost import CatBoostRegressor
    from sklearn.model_selection import RandomizedSearchCV

    def small_model(*args):
        return {
            "CatBoost": CatBoostRegressor(
                verbose=False, thread_count=1, allow_writing_files=False, depth=2
            )
        }

    sizes = []
    fit = RandomizedSearchCV.fit

    def record_fit(self, x, y, **kwargs):
        sizes.append(len(x))
        return fit(self, x, y, **kwargs)

    monkeypatch.setattr(training, "estimators", small_model)
    monkeypatch.setitem(PARAM_GRIDS, "CatBoost", {"model__iterations": [3]})
    monkeypatch.setattr(RandomizedSearchCV, "fit", record_fit)
    model, baseline = training.train_segment(
        "entire", tmp_path, benchmark=True, tune=True, n_iter=1, eda=True
    )
    assert sizes == [192] * 5 + [240]
    assert json.loads(model["best_params"]) == {"model__iterations": 3}
    assert model["selected"] and not baseline["selected"]
    assert baseline["model"] == "DistrictMedian"
    assert baseline["n_test"] == model["n_test"] == 60
    assert pd.read_csv(tmp_path / "entire_district_prices.csv")["count"].sum() == 240
    assert pd.read_csv(tmp_path / "entire_district_errors.csv")["n"].sum() == 60
    ranks = pd.read_csv(tmp_path / "entire_CatBoost_importance.csv")
    assert ranks.share.sum() == pytest.approx(1.0)
