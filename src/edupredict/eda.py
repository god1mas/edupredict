"""Descriptive EDA of all original Dataset 2 rows; never used for selection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


def summarize_raw(frame: pd.DataFrame, sha256: str) -> dict:
    numeric = list(NUMERIC_FEATURES) + [TARGET]
    descriptive = {}
    outliers = {}
    for name in numeric:
        series = frame[name]
        stats = series.describe()
        descriptive[name] = {
            "count": int(stats["count"]),
            "missing": int(series.isna().sum()),
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
            "min": float(stats["min"]),
            "q25": float(stats["25%"]),
            "median": float(stats["50%"]),
            "q75": float(stats["75%"]),
            "max": float(stats["max"]),
        }
        q1, q3 = stats["25%"], stats["75%"]
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers[name] = {
            "method": "Tukey 1.5xIQR; diagnostic only, no removal",
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "count": int(((series < lower) | (series > upper)).sum()),
        }
    categories = {}
    for name in CATEGORICAL_FEATURES:
        counts = frame[name].value_counts(dropna=False)
        categories[name] = {
            "non_missing_unique": int(frame[name].nunique(dropna=True)),
            "counts": {"<MISSING>" if pd.isna(value) else str(value): int(count)
                       for value, count in counts.items()},
        }
    correlations = frame[numeric].corr(method="pearson")[TARGET]
    return {
        "scope": "All original rows; descriptive only. Do not use for feature selection or fitting.",
        "raw_sha256": sha256,
        "shape": {"rows": int(len(frame)), "columns": int(len(frame.columns))},
        "column_dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "missing_values_total": int(frame.isna().sum().sum()),
        "missing_values_by_column": {name: int(count) for name, count in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "numeric_descriptive": descriptive,
        "categorical_distributions": categories,
        "target_distribution": {str(value): int(count) for value, count in
                                frame[TARGET].value_counts().sort_index().items()},
        "target_101_count": int(frame[TARGET].eq(101).sum()),
        "numeric_pearson_with_target": {name: float(value) for name, value in correlations.items()},
        "iqr_outliers": outliers,
    }


def _save(fig: plt.Figure, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(destination)


def save_figures(frame: pd.DataFrame, directory: Path) -> list[str]:
    """Render compact PNGs sequentially and close each figure to limit RAM."""

    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].hist(frame[TARGET], bins=np.arange(frame[TARGET].min() - .5,
                                               frame[TARGET].max() + 1.5, 1), color="#3165d8")
    axes[0].set(title="Exam_Score frequency (raw)", xlabel="Score", ylabel="Students")
    axes[1].boxplot(frame[TARGET].dropna(), vert=False)
    axes[1].set(title="Exam_Score boxplot (raw)", xlabel="Score")
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_target_distribution.png"))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, name in zip(axes.flat, NUMERIC_FEATURES):
        axis.hist(frame[name].dropna(), bins=20, color="#2c8e9e")
        axis.set(title=name, ylabel="Students")
    fig.suptitle("Numeric input distributions (raw)")
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_numeric_distributions.png"))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, name in zip(axes.flat, NUMERIC_FEATURES):
        axis.boxplot(frame[name].dropna(), vert=False)
        axis.set(title=name)
    fig.suptitle("Numeric input boxplots (raw; IQR flags are diagnostic)")
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_numeric_boxplots.png"))

    fig, axes = plt.subplots(4, 4, figsize=(15, 11))
    for axis, name in zip(axes.flat, CATEGORICAL_FEATURES):
        counts = frame[name].fillna("<MISSING>").value_counts()
        axis.bar([str(value) for value in counts.index], counts.values, color="#6366a9")
        axis.set_title(name, fontsize=9)
        axis.tick_params(axis="x", labelrotation=25, labelsize=7)
        axis.tick_params(axis="y", labelsize=7)
    for axis in list(axes.flat)[len(CATEGORICAL_FEATURES):]:
        axis.axis("off")
    fig.suptitle("Categorical input distributions (raw)")
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_categorical_distributions.png"))

    missing = frame.isna().sum()
    fig, axis = plt.subplots(figsize=(9, 3.5))
    observed = missing[missing > 0].sort_values(ascending=False)
    axis.bar(observed.index, observed.values, color="#d17b34")
    axis.set(title="Missing values in original CSV", ylabel="Cells")
    axis.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_missing_values.png"))

    numeric = list(NUMERIC_FEATURES) + [TARGET]
    corr = frame[numeric].corr(method="pearson")
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(numeric)), numeric, rotation=45, ha="right")
    axis.set_yticks(range(len(numeric)), numeric)
    for row in range(len(numeric)):
        for col in range(len(numeric)):
            axis.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("Numeric Pearson correlations (raw, descriptive only)")
    fig.colorbar(image, ax=axis, shrink=.75)
    fig.tight_layout()
    paths.append(_save(fig, directory / "02_numeric_correlation_heatmap.png"))

    return paths
