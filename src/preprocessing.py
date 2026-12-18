"""Schema shared by the two original TFM pipelines."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from pricing import verified_file

from .feature_engineering import synthetic_listings

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
ROOM_FLAGS = ["room_type_Private room", "room_type_Otros"]


def schema_for(segment):
    if segment not in ("entire", "private"):
        raise ValueError("Expected entire or private")
    original = json.loads(verified_file(f"{segment}.json").read_text(encoding="utf-8"))
    # Read column names and order only. Refit all parameters inside each fold.
    return {
        key: original[key]
        for key in ("feature_cols", "neighbourhood_cols", "property_cols")
    }


def load_segment(segment, path=None, price_cap=250):
    schema = schema_for(segment)
    columns = schema["feature_cols"]
    required = columns + ROOM_FLAGS + ["price"]
    data = (
        synthetic_listings(schema)
        if path is None
        else pd.read_csv(path, usecols=required)
    )
    data = data[required].apply(pd.to_numeric, errors="raise").dropna()
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Non-finite training data")
    if not data[ROOM_FLAGS].isin([0, 1]).all().all():
        raise ValueError("Room flags must be binary")
    mask = (
        (data[ROOM_FLAGS[0]] == int(segment == "private"))
        & (data[ROOM_FLAGS[1]] == 0)
        & (data.price > 0)
        & (data.price <= price_cap)
    )
    selected = data.loc[mask]
    if len(selected) < 20:
        raise ValueError(f"Too few complete rows for {segment}: {len(selected)}")
    return selected[columns], np.log1p(selected.price)


def make_preprocessor(segment):
    schema = schema_for(segment)
    names = schema["feature_cols"]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), names[:23]),
            ("bin", "passthrough", names[23:28]),
            ("nbh", "passthrough", schema["neighbourhood_cols"]),
            ("pty", "passthrough", schema["property_cols"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
