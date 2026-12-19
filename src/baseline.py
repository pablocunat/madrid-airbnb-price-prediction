"""District median reference, fitted separately on every training fold."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

PREFIX = "neighbourhood_group_cleansed_"


def districts(x):
    flags = x.filter(regex=f"^{PREFIX}")
    if (
        flags.empty
        or not flags.isin([0, 1]).all().all()
        or (flags.sum(axis=1) > 1).any()
    ):
        raise ValueError("Invalid district indicators")
    # Arganzuela was dropped during one-hot encoding. idxmax alone returns Barajas.
    labels = flags.idxmax(axis=1).str.removeprefix(PREFIX)
    return labels.mask(flags.sum(axis=1).eq(0), "Arganzuela")


class DistrictMedian(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        prices = pd.Series(np.expm1(np.asarray(y)), index=X.index)
        self.medians_ = prices.groupby(districts(X)).median()
        self.fallback_ = prices.median()
        return self

    def predict(self, X):
        prices = districts(X).map(self.medians_).fillna(self.fallback_)
        return np.log1p(prices.to_numpy())
