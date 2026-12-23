# Explainable AI with SHAP values

What does a model of Californian house prices learn, and how far can its explanation be trusted? The [notebook](california_housing_shap.ipynb) trains a model on the 20,640 districts of the 1990 California census, checks that it is worth explaining, and then explains it with SHAP values: globally, feature by feature, and one district at a time.

![Map of California: the effect of the location on the predicted value, red on the coast around San Francisco and Los Angeles, blue inland.](images/location-effect.png)

## What it finds

- **The model learnt the map.** Nobody told it where the coast is, yet the location alone moves a predicted value from about −$110,000 inland to +$150,000 in the Bay Area and around Los Angeles.
- **A random split flatters it.** Gradient boosting scores R² 0.84 on a random test set, but 0.68 when whole regions are held out. Much of what it knows is what the neighbours cost.
- **Income is the strongest single feature,** worth up to +$240,000. Its effect flattens at the top, partly because the census capped values at $500,000: the model learnt the cap, not a law of the market.
- **"Feature importance" is three different numbers.** SHAP ranks income first, permutation importance ranks latitude first, and a random forest's built-in importance gives each coordinate less than a fifth of income's weight. The notebook explains why.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
make notebook     # runs the notebook top to bottom, in a few seconds
make ci           # lint (notebook included), types, tests
```

## What changed since the 2022 version

| 2022 | Now |
|:---|:---|
| `shap.Explainer(model.predict, X_test)`: the model treated as a black box, the whole test set as background, 13 minutes | `TreeExplainer` reads the trees: exact values for the whole test set in under a second |
| No `random_state`: different numbers on every run | Every split and model is seeded |
| The model was never scored | Compared with a baseline, a linear model and the old random forest, and validated on held-out regions |
| A random forest with default settings | Gradient boosting: more accurate (R² 0.835 against 0.804) and fast to explain |
| An importance function that was never called, used `np` without importing it, and normalised with softmax | Tested helpers in `src/xai_shap`, with shares of the total; one test checks SHAP against the closed form of a linear model |
| A force plot named in a commit, but missing | Waterfall charts, which also render on GitHub |
| Plots without interpretation | Every chart is read, and a final section says what SHAP values cannot tell |
| No dependencies listed | A lockfile, CI that runs the notebook, monthly dependency updates |

## Layout

```
california_housing_shap.ipynb   the analysis
src/xai_shap/explain.py         importance, additivity check, combined effects, spatial groups
tests/                          tests of the helpers
images/                         the map above, written by the notebook
```
