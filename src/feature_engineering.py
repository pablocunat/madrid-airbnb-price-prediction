"""Reproduce the geographic experiment and generate a small offline example."""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

LANDMARKS = {
    "sol": (40.4168, -3.7038),
    "granvia": (40.4200, -3.7058),
    "ifema": (40.4637, -3.6167),
    "atocha": (40.4066, -3.6890),
    "airport": (40.4983, -3.5676),
    "bernabeu": (40.4531, -3.6883),
}


def add_distances(frame):
    """Great-circle distances in km. Not used by the final 64-feature models."""
    coords = np.radians(frame[["latitude", "longitude"]].to_numpy(dtype=float))
    sites = np.radians(list(LANDMARKS.values()))
    distances = 6371 * haversine_distances(coords, sites)
    return frame.assign(
        **{f"distance_{name}_km": distances[:, i] for i, name in enumerate(LANDMARKS)}
    )


def synthetic_listings(schema, size=600, seed=42):
    """Invent listings from scratch. No TFM observations or fitted statistics."""
    rng = np.random.default_rng(seed)
    private = np.arange(size) % 2
    guests = rng.integers(1, 7, size)
    reviews = rng.integers(0, 100, size)
    df = pd.DataFrame(
        {
            "room_type_Private room": private,
            "room_type_Otros": 0,
            "accommodates": guests,
            "bedrooms": np.ceil(guests / 2),
            "beds": guests,
            "bathrooms_num": rng.integers(1, 3, size),
            "host_acceptance_rate": rng.integers(50, 101, size),
            "host_response_rate": rng.integers(60, 101, size),
            "host_years": rng.uniform(1, 15, size),
            "review_scores_rating": rng.integers(65, 101, size),
            "review_scores_cleanliness": rng.integers(5, 11, size),
            "review_scores_location": rng.integers(5, 11, size),
            "number_of_reviews": reviews,
            "reviews_per_month": reviews / 24,
            "availability_365": rng.integers(0, 366, size),
            "n_amenities": rng.integers(5, 50, size),
            "n_host_verifications": rng.integers(1, 8, size),
            "calculated_host_listings_count": rng.integers(1, 10, size),
            "latitude": rng.uniform(40.39, 40.46, size),
            "longitude": rng.uniform(-3.74, -3.66, size),
            "host_is_superhost": rng.integers(0, 2, size),
            "host_identity_verified": rng.integers(0, 2, size),
            "instant_bookable": rng.integers(0, 2, size),
            "private_bath": np.where(private, rng.integers(0, 2, size), 1),
            "has_reviews": (reviews > 0).astype(int),
        }
    )
    for name in schema["feature_cols"]:
        if name.startswith("score_"):
            df[name] = rng.random(size)
    for name in schema["neighbourhood_cols"] + schema["property_cols"]:
        df[name] = 0
    df["neighbourhood_group_cleansed_Centro"] = (df.longitude > -3.70).astype(int)
    df["property_type_Private room in apartment"] = private
    df["price"] = np.maximum(
        10,
        55 + guests * 12 - private * 45 + 18 * df.score_lujo + rng.normal(0, 10, size),
    )
    return df
