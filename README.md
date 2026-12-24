# Explainable AI with SHAP values

[![CI](https://github.com/piotr-druzdzel/Explainable-AI-with-SHAP-values/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Explainable-AI-with-SHAP-values/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**What does a model of Californian house prices learn, and how far can its explanation be trusted?**

The [notebook](california_housing_shap.ipynb) trains a gradient-boosting model on the 20,640 districts of the 1990 California census. It checks that the model is worth explaining, then takes it apart with SHAP values: globally, feature by feature, and one district at a time. It ends with what such explanations cannot tell.

![Map of California: the effect of the location on the predicted value, red along the coast around San Francisco and Los Angeles, blue inland.](images/location-effect.png)

## Key findings

### 1. The model is accurate, but much of what it knows is where a district is

![Bar chart of R² by model: baseline 0.00, linear regression 0.58, random forest 0.80, gradient boosting 0.83, and gradient boosting on regions it has never seen 0.68.](images/accuracy.png)

Gradient boosting beats a linear model and the random forest of the 2022 version. A random train/test split, however, puts neighbouring districts on both sides, and neighbours cost about the same. With whole regions held out, R² falls from 0.83 to 0.68. Any explanation of this model is an explanation of a model that leans on the neighbourhood.

### 2. Income matters most, until the census cap

![Beeswarm plot of SHAP values for the eight features; income has the widest spread, followed by latitude, longitude and average occupancy.](images/beeswarm.png)

Median income is the strongest single feature: high income raises the predicted value by up to about $240,000, low income takes up to $100,000 away. Crowded districts (high average occupancy) are cheaper. Rooms, age and population matter little once income and location are known.

![SHAP value of median income against median income: it rises almost linearly and flattens above about 9, i.e. $90,000 a year.](images/income.png)

The effect of income flattens at the top. Part of that is an artefact: the census recorded values only up to $500,000, so the model cannot learn how much more the richest districts are worth. It learnt the cap, not a law of the market.

### 3. The model learnt the map of California

Latitude and longitude only mean something together. Their summed SHAP values (the map at the top) show what the location alone adds: up to about +$150,000 in the Bay Area and around Los Angeles, and down to about −$110,000 in the Central Valley and the inland east. Nobody told the model where the coast is.

### 4. "Feature importance" depends on which method you ask

![Grouped bar chart: SHAP ranks income first, permutation importance ranks latitude first, random-forest impurity gives income over half and each coordinate under a tenth.](images/importance-methods.png)

- **SHAP** ranks income first, then the two coordinates.
- **Permutation importance** ranks latitude first. It shuffles one column at a time, and a shuffled latitude puts a district at an impossible place, in the sea or the desert. The model's error there says little about the real world.
- **Random-forest impurity**, the number scikit-learn reports by default, gives income over half of the total and each coordinate under a tenth. It is computed on training data and is known to be biased.

Before quoting a ranking, say which one it is.

### 5. Any single prediction can be taken apart

![Waterfall chart for the most expensive district: from the average of $207,000, income adds $182,000, latitude $73,000, occupancy $29,000 and longitude $28,000, reaching $531,000.](images/waterfall.png)

The most expensive district in the test set, predicted at $531,000, starts from the average prediction of $207,000. Its income adds $182,000 and its location about $100,000. The SHAP values of every district add up exactly to its prediction; the notebook checks this rather than assuming it.

## What SHAP values do not tell you

- **They explain the model, not the world.** "Income adds $200,000" says what the model does with income, not what raising a district's income would do.
- **Correlated features share the credit,** and how they share it depends on the explainer, not on reality.
- **An explanation is only as good as the model.** On regions it has never seen, the model loses a fifth of its accuracy, and its explanations deserve the same discount.
- **The data are from 1990.** Prices, and the map of what is expensive, have changed since.

## Method

| | |
|:---|:---|
| Data | `sklearn.datasets.fetch_california_housing`: 20,640 districts, 8 features, median value in $100,000 |
| Model | `HistGradientBoostingRegressor`, compared with a mean baseline, linear regression and a random forest |
| Validation | 80/20 split, plus 5-fold cross-validation with whole one-degree cells of latitude and longitude held out |
| Explainer | `shap.TreeExplainer`: exact SHAP values from the trees, the whole test set in under a second |
| Reproducibility | One seed for every split and model, a lockfile for every dependency |

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
make notebook     # runs the notebook top to bottom in a few seconds and rewrites the charts in images/
make ci           # lint (the notebook included), types and tests
```

Every chart in this README is written by the notebook, so it always matches the code and the data.

## Project structure

```
california_housing_shap.ipynb   the analysis
src/xai_shap/explain.py         importance, additivity check, combined effects, spatial groups
tests/                          tests of the helpers, one against the closed form of a linear model
images/                         the charts above, written by the notebook
```

## What changed since the 2022 version

The first version, written in December 2022, explained a default random forest. A review four years later found:

| 2022 | Now |
|:---|:---|
| The model-agnostic `shap.Explainer(model.predict, X_test)`, with the whole test set as background: 13 minutes | `TreeExplainer`: exact values in under a second |
| No seed: different numbers on every run | Every split and model is seeded |
| The model was never scored | Compared with baselines and validated on held-out regions |
| An importance helper that was never called, used `np` without importing it, and normalised with softmax | Tested helpers that give each feature's share of the total |
| A force plot named in a commit message, but missing | Waterfall charts, which also render on GitHub |
| Plots without interpretation | Every chart is read, and its limits are stated |
| No list of dependencies | A lockfile, CI that runs the notebook |

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The California housing data is not part of the repository: scikit-learn downloads it when the notebook runs.
