"""Headless PNG reports. Import only when --plots is requested."""

import numpy as np
from matplotlib.figure import Figure

PURPLE = "#6346bd"
TEAL = "#10786a"


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")


def plot_eda(price, corr, by_district, segment, output):
    fig = Figure(figsize=(10, 4))
    raw, log = fig.subplots(1, 2)
    raw.hist(price, bins=40, color=PURPLE)
    raw.axvline(
        price.quantile(0.95), color="black", ls="--", label="p95 de entrenamiento"
    )
    raw.legend()
    raw.set(xlabel="Precio (€)", ylabel="Anuncios")
    log.hist(np.log1p(price), bins=40, color=TEAL)
    log.set(xlabel="log(1 + precio)", ylabel="Anuncios")
    save(fig, output / f"{segment}_prices.png")

    fig = Figure(figsize=(10, 9))
    ax = fig.subplots()
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = range(len(corr))
    ax.set_xticks(ticks, corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(ticks, corr.index, fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.75)
    ax.set_title(f"Correlaciones de entrenamiento · {segment}")
    save(fig, output / f"{segment}_correlations.png")

    medians = by_district["median"].sort_values()
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    ax.barh(medians.index, medians, color=TEAL)
    ax.set(
        xlabel="Mediana de entrenamiento (€)", title=f"Precio por distrito · {segment}"
    )
    save(fig, output / f"{segment}_district_prices.png")


def plot_importance(importance, name, segment, output):
    top = importance.head(15).iloc[::-1]
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    ax.barh(top.feature, top.share, color=PURPLE)
    ax.set(title=f"{name} · {segment}", xlabel=f"Peso relativo ({top.method.iloc[0]})")
    save(fig, output / f"{segment}_{name}_importance.png")


def plot_errors(errors, name, segment, output):
    fig = Figure(figsize=(11, 4))
    residuals, absolute = fig.subplots(1, 2)
    residuals.scatter(
        errors.predicted_eur, errors.residual_eur, s=10, alpha=0.4, color=PURPLE
    )
    residuals.axhline(0, color="black", ls="--")
    residuals.set(xlabel="Precio predicho (€)", ylabel="Real − predicho (€)")
    absolute.hist(errors.error_eur, bins=35, color=TEAL)
    absolute.axvline(errors.error_eur.median(), color="black", ls="--", label="Mediana")
    absolute.legend()
    absolute.set(xlabel="Error absoluto (€)", ylabel="Anuncios")
    fig.suptitle(f"Prueba · {name} · {segment}")
    save(fig, output / f"{segment}_errors.png")


def plot_comparison(report, segment, output):
    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    colors = np.where(report.selected, TEAL, PURPLE)
    if report.selection_metric.iloc[0] == "r2":
        scores, spread = report.cv_r2_log, report.cv_std
        label = "R² logarítmico medio ± desviación estándar"
    else:
        scores, spread = report.cv_mae_eur, report.cv_mae_std
        label = "MAE medio ± desviación estándar (€)"
    ax.barh(report.model, scores, xerr=spread, color=colors, capsize=4)
    ax.set(title=f"Validación cruzada · {segment}", xlabel=label)
    save(fig, output / f"{segment}_comparison.png")
