import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sklearn.model_selection import train_test_split  # noqa: E402

from pricing import PriceModel, load_model  # noqa: E402
from src.feature_engineering import LANDMARKS, add_distances  # noqa: E402
from src.preprocessing import SEED, load_segment  # noqa: E402
from src.training_pipeline import train_segment  # noqa: E402
from src.zero_shot_pipeline import LABELS, enrich  # noqa: E402


@pytest.mark.parametrize("segment", ["entire", "private"])
def test_training_round_trip(segment, tmp_path):
    from catboost import CatBoostRegressor
    from lightgbm import Booster

    rows = train_segment(segment, tmp_path)
    assert len(rows) == 1
    x, y = load_segment(segment)
    assert "price" not in x and x.shape == (300, 64)
    train, test, _, truth = train_test_split(x, y, test_size=0.2, random_state=SEED)
    meta = json.loads((tmp_path / f"{segment}.json").read_text(encoding="utf-8"))
    assert meta["feature_cols"] == load_model(segment).metadata["feature_cols"]
    np.testing.assert_allclose(meta["center"], train.iloc[:, :23].mean())
    if segment == "entire":
        trees = CatBoostRegressor().load_model(str(tmp_path / "entire.cbm"))
    else:
        trees = Booster(model_file=str(tmp_path / "private.txt"))
    restored = PriceModel(segment, meta, trees)
    mae = np.abs(np.expm1(restored.predict(test)) - np.expm1(truth)).mean()
    assert rows[0]["mae_eur"] == pytest.approx(mae)
    shap = pd.read_csv(tmp_path / f"{segment}_shap.csv")
    assert set(shap.feature) == set(x.columns)


def test_zero_shot_preserves_rows_and_matches_labels():
    def classify(texts, **options):
        assert len(texts) == 1 and len(texts[0]) == 1000
        assert options["multi_label"]
        return [{"labels": list(reversed(LABELS)), "scores": [0.9, 0.8, 0.6, 0.5, 0.1]}]

    source = pd.DataFrame(
        {"description_es_v2": [None, "x" * 1500, "breve"]}, index=[7, 9, 23]
    )
    out = enrich(source, classify)
    assert "description_es_v2" not in out
    assert out.loc[9, "score_lujo"] == 0.1
    assert out.loc[[7, 23]].isna().all().all()


def test_geographic_features():
    points = pd.DataFrame([LANDMARKS["sol"]], columns=["latitude", "longitude"])
    row = add_distances(points).iloc[0]
    assert row.distance_sol_km == 0
    assert 10 < row.distance_airport_km < 20
