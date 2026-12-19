"""Training-only summaries, separate from the final test evaluation."""

import numpy as np

from .baseline import districts


def describe_training(x, y_log, output, segment, plots=False):
    numeric = x.iloc[:, :23].assign(price=np.expm1(y_log))
    summary = numeric.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary.to_csv(output / f"{segment}_summary.csv")
    corr = numeric.corr()
    corr.to_csv(output / f"{segment}_correlations.csv")
    by_district = numeric.price.groupby(districts(x)).agg(["count", "median", "mean"])
    by_district.to_csv(output / f"{segment}_district_prices.csv")
    if plots:
        from .visualization import plot_eda

        plot_eda(numeric.price, corr, by_district, segment, output)
