"""Small, tested building blocks for the notebook.

The 2022 notebook computed feature importance inline, normalised it with softmax and never
called it. Softmax does not turn importances into shares: it exaggerates the largest and
depends on the scale of the target. The share of the total is what a reader expects.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import shap


def importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Global importance: the mean absolute SHAP value of each feature, and its share.

    Sorted from the most to the least important feature.
    """
    values = np.abs(np.asarray(explanation.values))
    if values.ndim != 2:
        raise ValueError("expected one row of SHAP values per explained sample")
    mean_abs = pd.Series(values.mean(axis=0), index=list(explanation.feature_names))
    total = mean_abs.sum()
    table = pd.DataFrame(
        {
            "mean_abs_shap": mean_abs,
            "share": mean_abs / total if total > 0 else mean_abs * 0.0,
        }
    )
    return table.sort_values("mean_abs_shap", ascending=False)


def additivity_error(explanation: shap.Explanation, predictions: Sequence[float]) -> float:
    """The largest gap between a prediction and its base value plus its SHAP values.

    SHAP values are additive by construction. A gap larger than rounding error means the
    explanation does not describe the model it claims to describe.
    """
    reconstructed = np.asarray(explanation.base_values) + np.asarray(explanation.values).sum(axis=1)
    return float(np.max(np.abs(reconstructed - np.asarray(predictions))))


def combined_effect(explanation: shap.Explanation, features: Sequence[str]) -> np.ndarray:
    """The summed SHAP values of several features, one number per sample.

    Latitude and longitude only mean something together: their sum is the effect of the
    location as a whole.
    """
    names = list(explanation.feature_names)
    missing = [feature for feature in features if feature not in names]
    if missing:
        raise KeyError(f"unknown features: {missing}")
    columns = [names.index(feature) for feature in features]
    return np.asarray(explanation.values)[:, columns].sum(axis=1)


def spatial_cells(latitude: pd.Series, longitude: pd.Series, size: float = 1.0) -> pd.Series:
    """A label for the grid cell of ``size`` degrees each point falls in.

    Used as groups for cross-validation: whole regions are held out together, so the score
    tells how the model does on a region it has never seen.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    rows = (latitude // size).astype(int).astype(str)
    columns = (longitude // size).astype(int).astype(str)
    cells: pd.Series = rows + "_" + columns
    return cells
