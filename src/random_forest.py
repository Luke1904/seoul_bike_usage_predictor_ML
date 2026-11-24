"""Tune random-forest regressors for continuous bike-demand prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from evaluation import calculate_metrics
from experiment import BikeDemandExperiment
from models import (
    TARGET,
    HOURLY_BASELINE_NAME,
    RANDOM_FOREST_MODEL_FAMILY,
    RF_CALENDAR_FEATURES_NAME,
    RF_CALENDAR_WEATHER_FEATURES_NAME,
    RF_CALENDAR_SEASONS_FEATURES_NAME,
    RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME,
    CATEGORICAL_FEATURES,
    CALENDAR_FEATURES_WITHOUT_SEASONS,
    CALENDAR_FEATURES_WITH_SEASONS,
    WEATHER_FEATURES,
    fit_hourly_baseline,
    predict_hourly_baseline,
)


SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
DATA_FILE = SRC_DIR / "data" / "SeoulBikeData.csv"
RESULTS_DIR = ROOT_DIR / "results"

SEED = 42
N_TREES = 100
N_SPLITS = 5

PARAM_GRID = {
    "max_features": [1.0, 0.5, 0.33],
    "min_samples_leaf": [1, 5, 10],
    "max_depth": [None, 20],
}

FEATURE_SETS = {
    RF_CALENDAR_FEATURES_NAME:
        CALENDAR_FEATURES_WITHOUT_SEASONS,
    RF_CALENDAR_WEATHER_FEATURES_NAME:
        CALENDAR_FEATURES_WITHOUT_SEASONS + WEATHER_FEATURES,
    RF_CALENDAR_SEASONS_FEATURES_NAME:
        CALENDAR_FEATURES_WITH_SEASONS,
    RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME:
        CALENDAR_FEATURES_WITH_SEASONS + WEATHER_FEATURES,
}


def make_design_matrix(data, features):
    categorical = [
        feature for feature in CATEGORICAL_FEATURES
        if feature in features
    ]
    return pd.get_dummies(
        data[features],
        columns=categorical,
    )


def tune_random_forest(train, validation, features):
    x_train = make_design_matrix(train, features)
    x_validation = make_design_matrix(
        validation,
        features,
    ).reindex(columns=x_train.columns, fill_value=0)

    search = GridSearchCV(
        RandomForestRegressor(
            n_estimators=N_TREES,
            random_state=SEED,
            n_jobs=-1,
        ),
        PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=N_SPLITS),
        scoring="neg_mean_absolute_error",
    )
    search.fit(x_train, train[TARGET])
    predictions = search.best_estimator_.predict(x_validation)
    return search, predictions


def print_weather_improvement(results):
    lookup = results.set_index("Features")
    comparisons = [
        (
            RF_CALENDAR_FEATURES_NAME,
            RF_CALENDAR_WEATHER_FEATURES_NAME,
        ),
        (
            RF_CALENDAR_SEASONS_FEATURES_NAME,
            RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME,
        ),
    ]
    for calendar, weather in comparisons:
        old_mae, old_rmse = lookup.loc[
            calendar, ["MAE", "RMSE"]
        ]
        new_mae, new_rmse = lookup.loc[
            weather, ["MAE", "RMSE"]
        ]
        print(f"\nWeather improvement over '{calendar}':")
        print(
            f"  MAE: {old_mae - new_mae:.2f} "
            f"({(old_mae - new_mae) / old_mae * 100:.2f}%)"
        )
        print(
            f"  RMSE: {old_rmse - new_rmse:.2f} "
            f"({(old_rmse - new_rmse) / old_rmse * 100:.2f}%)"
        )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    experiment = BikeDemandExperiment(DATA_FILE)
    train = experiment.train
    validation = experiment.validation
    y_validation = experiment.y_validation

    baseline = fit_hourly_baseline(train)
    baseline_predictions = predict_hourly_baseline(
        baseline,
        validation,
    )
    baseline_mae, baseline_rmse = calculate_metrics(
        y_validation,
        baseline_predictions,
    )

    rows = [{
        "Model": HOURLY_BASELINE_NAME,
        "Features": "Hour",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
    }]

    for feature_name, features in FEATURE_SETS.items():
        search, predictions = tune_random_forest(
            train,
            validation,
            features,
        )
        mae, rmse = calculate_metrics(
            y_validation,
            predictions,
        )
        rows.append({
            "Model": RANDOM_FOREST_MODEL_FAMILY,
            "Features": feature_name,
            "MAE": mae,
            "RMSE": rmse,
            "CV MAE": -search.best_score_,
            **search.best_params_,
        })

    results = pd.DataFrame(rows)
    output_path = RESULTS_DIR / "rf_results.csv"
    results.to_csv(output_path, index=False)

    print(
        f"\nOctober 2018 validation results "
        f"({len(y_validation)} observations)\n"
    )
    print(results.round(2).to_string(index=False))
    print_weather_improvement(
        results.loc[
            results["Model"] == RANDOM_FOREST_MODEL_FAMILY
        ]
    )
    print(f"\nResults table saved to {output_path}")


if __name__ == "__main__":
    main()

fi_features = CALENDAR_FEATURES_WITH_SEASONS + WEATHER_FEATURES
fi_model, fi_cols = fitted[WEA]
X_val_fi = make_X(validation, fi_features).reindex(columns=fi_cols, fill_value=0)


def original_feature(column):
    """Map a one-hot column such as 'Hour_18' back to its variable 'Hour'."""
    for f in CATEGORICAL:
        if column.startswith(f + "_"):
            return f
    return column

groups = {}
for c in fi_cols:
    groups.setdefault(original_feature(c), []).append(c)

direct = (pd.Series(fi_model.feature_importances_, index=fi_cols)
          .groupby(original_feature).sum())

rng = np.random.default_rng(SEED)
fi_mae, _ = calculate_metrics(y_val, fi_model.predict(X_val_fi))
N_REPEATS = 10

perm_mean, perm_std = {}, {}
for feature, feature_cols in groups.items():
    increases = []
    for _ in range(N_REPEATS):
        X_shuffled = X_val_fi.copy()
        order = rng.permutation(len(X_shuffled))
        X_shuffled[feature_cols] = X_shuffled[feature_cols].to_numpy()[order]
        mae, _ = calculate_metrics(y_val, fi_model.predict(X_shuffled))
        increases.append(mae - fi_mae)
    perm_mean[feature] = np.mean(increases)
    perm_std[feature] = np.std(increases)

importance_table = pd.DataFrame({
    "Direct importance": direct,
    "Permutation: MAE increase": pd.Series(perm_mean),
    "Permutation: std": pd.Series(perm_std),
}).sort_values("Permutation: MAE increase", ascending=False)

print("\nFeature importance (random forest, calendar with seasons + weather)\n")
print(importance_table.round(3).to_string())
importance_table.to_csv("rf_feature_importance.csv")

order_direct = importance_table["Direct importance"].sort_values()
order_perm = importance_table["Permutation: MAE increase"].sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].barh(order_direct.index, order_direct.values)
axes[0].set_xlabel("Share of error reduction")
axes[0].set_title("Direct importance (training data)")
axes[1].barh(order_perm.index, order_perm.values,
             xerr=importance_table["Permutation: std"].reindex(order_perm.index))
axes[1].set_xlabel("Increase in October MAE when shuffled (bikes per hour)")
axes[1].set_title("Permutation importance (October validation)")
plt.tight_layout()
plt.show()

print("\nFeature importance table saved to rf_feature_importance.csv")
