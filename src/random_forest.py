"""Tune random-forest regressors for continuous bike-demand prediction."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files; no pop-up windows
import matplotlib.pyplot as plt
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
N_PERMUTATION_REPEATS = 10

CALENDAR_COLOUR = "#257de0"   # blue: calendar variables / calendar-only model
WEATHER_COLOUR = "#ec4647"    # red: weather variables / calendar + weather model
BASELINE_COLOUR = "#9c9c9c"   # grey: hourly mean baseline
ACTUAL_COLOUR = "#191919"     # near-black: observed rentals
WEEK_START = "2018-10-15"     # first day of the one-week chart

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


def verify_predictions(y_true, predictions, label):
    """Correctness check: one finite prediction per evaluation observation."""
    predictions = np.asarray(predictions)
    if len(predictions) != len(y_true):
        raise ValueError(
            f"{label}: {len(predictions)} predictions for {len(y_true)} observations")
    if not np.all(np.isfinite(predictions)):
        raise ValueError(f"{label}: predictions contain NaN or infinite values")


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


def original_feature(column):
    """Map a model column back to the variable it represents.

    One-hot columns such as 'Weekday_Monday' become 'Weekday', and the six
    Fourier hour terms (HourSin1-3, HourCos1-3) are grouped as 'Hour', so each
    variable is shuffled and reported as one unit.
    """
    if column.startswith("HourSin") or column.startswith("HourCos"):
        return "Hour"
    for feature in CATEGORICAL_FEATURES:
        if column.startswith(f"{feature}_"):
            return feature
    return column


def compute_feature_importance(model, validation, features):
    """Direct (impurity) and permutation importance, grouped by original variable."""
    x_train_columns = model.feature_names_in_
    x_validation = make_design_matrix(validation, features).reindex(
        columns=x_train_columns, fill_value=0,
    )
    y_validation = validation[TARGET]

    groups = {}
    for column in x_train_columns:
        groups.setdefault(original_feature(column), []).append(column)

    # Direct importance: built into the forest, summed over one-hot columns
    direct = (
        pd.Series(model.feature_importances_, index=x_train_columns)
        .groupby(original_feature)
        .sum()
    )

    # Permutation importance: increase in October MAE when a variable is shuffled
    rng = np.random.default_rng(SEED)
    base_mae, _ = calculate_metrics(y_validation, model.predict(x_validation))
    perm_mean, perm_std = {}, {}
    for feature, columns in groups.items():
        increases = []
        for _ in range(N_PERMUTATION_REPEATS):
            shuffled = x_validation.copy()
            order = rng.permutation(len(shuffled))
            shuffled[columns] = shuffled[columns].to_numpy()[order]
            mae, _ = calculate_metrics(y_validation, model.predict(shuffled))
            increases.append(mae - base_mae)
        perm_mean[feature] = np.mean(increases)
        perm_std[feature] = np.std(increases)

    table = pd.DataFrame({
        "Direct importance": direct,
        "Permutation MAE increase": pd.Series(perm_mean),
        "Permutation std": pd.Series(perm_std),
    })
    table["Group"] = [
        "Weather" if feature in WEATHER_FEATURES else "Calendar"
        for feature in table.index
    ]
    return table.sort_values("Permutation MAE increase", ascending=False)


def clean_label(feature):
    """Short axis labels: drop the units in brackets."""
    return feature.split("(")[0].strip()


def plot_feature_importance(table, output_path):
    """Side-by-side bars: direct vs permutation importance, same variable order."""
    order = table.sort_values("Permutation MAE increase").index
    colours = [
        WEATHER_COLOUR if table.loc[f, "Group"] == "Weather" else CALENDAR_COLOUR
        for f in order
    ]
    labels = [clean_label(f) for f in order]
    y = np.arange(len(order))

    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)

    axes[0].barh(y, table.loc[order, "Direct importance"], color=colours,
                 height=0.7)
    axes[0].set_title("Direct (impurity-based) importance\ntraining data",
                      fontsize=13)
    axes[0].set_xlabel("Share of total error reduction")

    axes[1].barh(y, table.loc[order, "Permutation MAE increase"],
                 xerr=table.loc[order, "Permutation std"], color=colours,
                 height=0.7, error_kw={"ecolor": "#666666", "capsize": 3,
                                       "elinewidth": 1})
    axes[1].set_title("Permutation importance\nOctober 2018 validation",
                      fontsize=13)
    axes[1].set_xlabel("Increase in MAE when shuffled (bikes per hour)")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    for ax in axes:
        ax.axvline(0, color="#666666", linewidth=1)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CALENDAR_COLOUR),
        plt.Rectangle((0, 0), 1, 1, color=WEATHER_COLOUR),
    ]
    fig.legend(handles, ["Calendar variable", "Weather variable"],
               loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_axes(ax, grid_axis="y"):
    """Shared look for all random forest charts."""
    ax.grid(axis=grid_axis, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_error_comparison(results, output_path):
    """MAE and RMSE for the baseline and the two main random forest models."""
    rows = [
        (HOURLY_BASELINE_NAME, "Hourly mean\nbaseline", BASELINE_COLOUR),
        (RF_CALENDAR_SEASONS_FEATURES_NAME, "RF calendar", CALENDAR_COLOUR),
        (RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME, "RF calendar\n+ weather",
         WEATHER_COLOUR),
    ]
    lookup = results.set_index("Model")
    rf = results.loc[results["Model"] == RANDOM_FOREST_MODEL_FAMILY].set_index(
        "Features")

    def value(key, metric):
        if key == HOURLY_BASELINE_NAME:
            return lookup.loc[HOURLY_BASELINE_NAME, metric]
        return rf.loc[key, metric]

    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        values = [value(key, metric) for key, _, _ in rows]
        bars = ax.bar([label for _, label, _ in rows], values,
                      color=[colour for _, _, colour in rows], width=0.6)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=11)
        ax.set_title(f"{metric}, October 2018 validation", fontsize=13)
        style_axes(ax)
    axes[0].set_ylabel("Error (bikes per hour)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_week(validation, baseline_predictions, calendar_predictions,
                         weather_predictions, output_path):
    """Observed vs predicted rentals for one October week."""
    timestamps = validation["Timestamp"]
    start = pd.Timestamp(WEEK_START)
    mask = ((timestamps >= start)
            & (timestamps < start + pd.Timedelta(days=7))).to_numpy()
    times = timestamps.to_numpy()[mask]

    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(times, validation[TARGET].to_numpy()[mask], color=ACTUAL_COLOUR,
            linewidth=2.2, label="Observed")
    ax.plot(times, np.asarray(baseline_predictions)[mask], color=BASELINE_COLOUR,
            linewidth=1.5, linestyle="--", label="Hourly mean baseline")
    ax.plot(times, np.asarray(calendar_predictions)[mask], color=CALENDAR_COLOUR,
            linewidth=2, label="RF calendar")
    ax.plot(times, np.asarray(weather_predictions)[mask], color=WEATHER_COLOUR,
            linewidth=2, label="RF calendar + weather")
    ax.set_ylabel("Bikes rented per hour")
    ax.set_title("Observed and predicted rentals, 15–21 October 2018",
                 fontsize=13)
    ax.legend(loc="upper center", ncol=4, frameon=False,
              bbox_to_anchor=(0.5, -0.1))
    ax.margins(x=0.01)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_validation, weather_predictions, output_path):
    """Residuals of the main random forest against its predictions."""
    predictions = np.asarray(weather_predictions)
    residuals = np.asarray(y_validation) - predictions

    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(predictions, residuals, s=36, color=WEATHER_COLOUR, alpha=0.5,
               edgecolors="white", linewidths=0.6)
    ax.axhline(0, color="#666666", linewidth=1)
    ax.set_xlabel("Predicted rentals (bikes per hour)")
    ax.set_ylabel("Residual: observed − predicted (bikes per hour)")
    ax.set_title("Residuals, RF calendar + weather, October 2018", fontsize=13)
    style_axes(ax, grid_axis="both")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
    verify_predictions(y_validation, baseline_predictions, HOURLY_BASELINE_NAME)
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

    searches = {}
    all_predictions = {}
    for feature_name, features in FEATURE_SETS.items():
        search, predictions = tune_random_forest(
            train,
            validation,
            features,
        )
        verify_predictions(y_validation, predictions, feature_name)
        searches[feature_name] = search
        all_predictions[feature_name] = predictions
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

    print(f"\nVerification passed: every one of the {len(y_validation)} "
          "October observations received exactly one finite prediction "
          "for each model.")

    results = pd.DataFrame(rows)

    # Normalised errors (Definition 2.2): % of mean observed October demand,
    # and percentage improvement over the hourly-mean baseline
    mean_demand = float(np.mean(y_validation))
    results["NMAE (%)"] = 100 * results["MAE"] / mean_demand
    results["NRMSE (%)"] = 100 * results["RMSE"] / mean_demand
    base = results.loc[results["Model"] == HOURLY_BASELINE_NAME].iloc[0]
    results["dNMAE vs baseline (%)"] = (
        100 * (base["NMAE (%)"] - results["NMAE (%)"]) / base["NMAE (%)"])
    results["dNRMSE vs baseline (%)"] = (
        100 * (base["NRMSE (%)"] - results["NRMSE (%)"]) / base["NRMSE (%)"])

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

    # Charts: error comparison, one week of predictions, residuals
    plot_error_comparison(results, RESULTS_DIR / "rf_error_comparison.png")
    plot_prediction_week(
        validation,
        baseline_predictions,
        all_predictions[RF_CALENDAR_SEASONS_FEATURES_NAME],
        all_predictions[RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME],
        RESULTS_DIR / "rf_prediction_week.png",
    )
    plot_residuals(
        y_validation,
        all_predictions[RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME],
        RESULTS_DIR / "rf_residuals.png",
    )

    # Feature importance for the main model: calendar with seasons + weather
    importance = compute_feature_importance(
        searches[RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME].best_estimator_,
        validation,
        FEATURE_SETS[RF_CALENDAR_WEATHER_SEASONS_FEATURES_NAME],
    )
    importance_path = RESULTS_DIR / "rf_feature_importance.csv"
    importance.to_csv(importance_path)
    print("\nFeature importance (random forest, calendar with seasons + weather)\n")
    print(importance.round(3).to_string())

    figure_path = RESULTS_DIR / "rf_feature_importance.png"
    plot_feature_importance(importance, figure_path)
    print(f"\nFeature importance saved to {importance_path} and {figure_path}")


if __name__ == "__main__":
    main()
