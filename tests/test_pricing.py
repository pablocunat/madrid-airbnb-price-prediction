import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import pricing


@pytest.mark.parametrize("segment", ["entire", "private"])
def test_features_and_contributions(segment):
    model = pricing.load_model(segment)
    meta = model.metadata
    assert len(meta["feature_cols"]) == len(set(meta["feature_cols"])) == 64
    assert "price" not in meta["feature_cols"]
    frame = pd.DataFrame([meta["means"]])
    original = frame.copy()
    predicted = model.predict(frame)
    assert 0 < np.expm1(predicted[0]) < 250
    np.testing.assert_allclose(model.contributions(frame).sum(axis=1), predicted)
    np.testing.assert_allclose(model.predict(frame[frame.columns[::-1]]), predicted)
    pd.testing.assert_frame_equal(frame, original)
    frame["latitude"] = np.nan
    with pytest.raises(ValueError):
        model.predict(frame)


def test_integrity_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(pricing, "MODEL_DIR", tmp_path)
    (tmp_path / "entire.cbm").write_bytes(b"modified")
    with pytest.raises(ValueError, match="no coincide"):
        pricing.load_model("entire")


def test_demo_with_manual_coordinates():
    demo = AppTest.from_file(
        str(pricing.MODEL_DIR.parent / "app.py"), default_timeout=60
    ).run()
    assert not demo.exception and not demo.error
    for label, mae in (("Apartamento completo", 27.34), ("Habitación privada", 19.50)):
        demo.radio[0].set_value(label).run()
        assert "prediction" not in demo.session_state
        assert demo.checkbox[0].value
        demo.button[0].click().run()
        assert not demo.error and not demo.exception
        result = demo.session_state["prediction"]
        assert result["model_label"] == label
        assert result["price"] > 0
        if label == "Apartamento completo":
            assert result["input_df"]["private_bath"].item() == 1
            assert (
                result["input_df"].filter(regex="^property_type_").sum(axis=1).item()
                == 0
            )
        assert result["input_df"]["review_scores_rating"].item() == 92
        assert round(result["mae"], 2) == mae
        demo.checkbox[1].check().run()
        demo.button[1].click().run()
        assert not demo.exception and not demo.warning and len(demo.dataframe) == 2


def test_reference_district():
    meta = pricing.load_model("entire").metadata
    centers = meta["district_centroids"]
    assert len(centers) == 21
    district = "neighbourhood_group_cleansed_Arganzuela"
    lat, lon = centers[district]
    assert pricing.nearest_district(lat, lon, centers) == district
    row = pricing.build_input_row(meta, lat, lon, district, "property_type_Other", {})
    assert row[meta["neighbourhood_cols"]].sum(axis=1).item() == 0
    assert row["property_type_Other"].item() == 1


def test_empty_location_clears_previous_result():
    demo = AppTest.from_file(
        str(pricing.MODEL_DIR.parent / "app.py"), default_timeout=60
    ).run()
    demo.button[0].click().run()
    assert "prediction" in demo.session_state
    demo.checkbox[0].uncheck().run()
    demo.text_input[0].set_value("   ")
    demo.button[0].click().run()
    assert demo.error and not demo.exception
    assert "prediction" not in demo.session_state
