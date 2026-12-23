from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.linear_model import LinearRegression

from xai_shap import additivity_error, combined_effect, importance, spatial_cells


def explanation(values: list[list[float]], base: float = 1.0) -> shap.Explanation:
    array = np.array(values)
    return shap.Explanation(
        values=array,
        base_values=np.full(len(array), base),
        data=np.zeros_like(array),
        feature_names=["a", "b", "c"],
    )


def test_importance_is_the_mean_absolute_value_and_its_share_of_the_total() -> None:
    table = importance(explanation([[1.0, -3.0, 0.0], [-1.0, 1.0, 0.0]]))

    assert list(table.index) == ["b", "a", "c"]
    assert table["mean_abs_shap"].tolist() == [2.0, 1.0, 0.0]
    assert table["share"].tolist() == pytest.approx([2 / 3, 1 / 3, 0.0])


def test_importance_of_an_explanation_that_is_all_zero_has_no_shares_to_divide() -> None:
    table = importance(explanation([[0.0, 0.0, 0.0]]))

    assert table["share"].tolist() == [0.0, 0.0, 0.0]


def test_additivity_error_measures_how_far_the_explanation_is_from_the_prediction() -> None:
    shap_values = explanation([[1.0, 2.0, 0.0], [0.5, 0.0, -0.5]], base=10.0)

    assert additivity_error(shap_values, [13.0, 10.0]) == 0.0
    assert additivity_error(shap_values, [13.0, 10.25]) == pytest.approx(0.25)


def test_combined_effect_sums_the_named_features() -> None:
    shap_values = explanation([[1.0, 2.0, 4.0], [-1.0, 0.5, 0.0]])

    assert combined_effect(shap_values, ["a", "c"]).tolist() == [5.0, -1.0]
    with pytest.raises(KeyError, match="'d'"):
        combined_effect(shap_values, ["a", "d"])


def test_spatial_cells_put_nearby_points_together_and_distant_ones_apart() -> None:
    latitude = pd.Series([34.05, 34.95, 37.77, -0.5])
    longitude = pd.Series([-118.24, -118.01, -122.42, -0.5])

    cells = spatial_cells(latitude, longitude)

    assert cells.tolist() == ["34_-119", "34_-119", "37_-123", "-1_-1"]
    with pytest.raises(ValueError, match="positive"):
        spatial_cells(latitude, longitude, size=0)


def test_on_a_linear_model_shap_values_are_weight_times_distance_from_the_mean() -> None:
    """The one case where SHAP values are known in closed form: a check on the whole chain."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=["a", "b", "c"])
    y = 3 * X["a"] - 2 * X["b"] + 0.5 * X["c"]
    model = LinearRegression().fit(X, y)

    # By default SHAP summarises the background with 100 random rows. With all of them, the
    # baseline is exactly the mean of X and the closed form holds to rounding error.
    background = shap.maskers.Independent(X, max_samples=len(X))
    shap_values = shap.LinearExplainer(model, background)(X.iloc[:5])

    expected = (X.iloc[:5] - X.mean()).to_numpy() * model.coef_
    np.testing.assert_allclose(shap_values.values, expected, atol=1e-9)
    assert additivity_error(shap_values, model.predict(X.iloc[:5])) < 1e-9
    assert list(importance(shap_values).index[:1]) == ["a"]
