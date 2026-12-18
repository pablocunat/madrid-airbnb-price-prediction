"""Inference with the original trees and the training split's preprocessing statistics."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import Booster

MODEL_DIR = Path(__file__).resolve().parent / "models"
FILES = {"entire": "entire.cbm", "private": "private.txt"}
SHA256 = {
    "entire.cbm": "b78943b5257ab675e71859020a3b87abeddff0faa9843a8a4a1edd3847f5f9f9",
    "entire.json": "bb32a3fbfa851b349745e27d1932827be375e71ff9a9b79b1b50445838eed783",
    "entire_shap.csv": "71edaad3283bd2e63f19b1789be861cf447ef6f9e43272eb84059b6efb64b6eb",
    "private.json": "e4b9b86f0cd082d0083311b2b77a051e856ab6fe418ba17b79171d17c0fc7205",
    "private.txt": "b647da862cf886af1b787e8f3e78472980955e69dc1be4a52c6044464d40f022",
    "private_shap.csv": "be6c79ce60986aecfee15b4debfbea85983f7848e1a542e5a758da98883c3f90",
}


def verified_file(name: str) -> Path:
    path = MODEL_DIR / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f"El archivo {name} no coincide con la versión esperada.")
    return path


@dataclass
class PriceModel:
    segment: str
    metadata: dict[str, Any]
    trees: CatBoostRegressor | Booster

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        data = frame[self.metadata["feature_cols"]].to_numpy(dtype=float, copy=True)
        if not np.isfinite(data).all():
            raise ValueError("Hay valores de entrada no válidos.")
        # StandardScaler was fitted only on the first 23 numeric columns.
        center = self.metadata["center"]
        numeric = data[:, : len(center)]
        numeric -= center
        numeric /= self.metadata["scale"]
        return data

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.trees.predict(self.transform(frame))

    def contributions(self, frame: pd.DataFrame) -> np.ndarray:
        data = self.transform(frame)
        if self.segment == "entire":
            return self.trees.get_feature_importance(Pool(data), type="ShapValues")
        return self.trees.predict(data, pred_contrib=True)


def load_model(segment: str) -> PriceModel:
    path = verified_file(FILES[segment])
    metadata = json.loads(verified_file(f"{segment}.json").read_text(encoding="utf-8"))
    if segment == "entire":
        trees = CatBoostRegressor().load_model(str(path))
    else:
        trees = Booster(model_file=str(path))
    return PriceModel(segment, metadata, trees)


def nearest_district(
    lat: float,
    lon: float,
    centroids: dict[str, tuple[float, float]],
) -> str | None:
    if not centroids:
        return None
    return min(
        centroids,
        key=lambda col: math.dist((lat, lon), centroids[col]),
    )


def build_input_row(
    metadata: dict[str, Any],
    lat: float,
    lon: float,
    district_col: str | None,
    property_col: str,
    values: dict[str, float],
) -> pd.DataFrame:
    row = dict(metadata["means"])
    row.update(values)
    row["latitude"] = lat
    row["longitude"] = lon

    # Arganzuela and Entire apartment are encoded by all-zero indicator groups.
    for col in metadata["neighbourhood_cols"]:
        row[col] = 1.0 if col == district_col else 0.0
    for col in metadata["property_cols"]:
        row[col] = 1.0 if col == property_col else 0.0

    return pd.DataFrame([{col: row.get(col, 0.0) for col in metadata["feature_cols"]}])
