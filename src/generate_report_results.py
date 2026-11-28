"""Generate the tables and figures required by the SWIM report outline."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from evaluation import calculate_metrics
from experiment import BikeDemandExperiment
from models import (
    TARGET,
    HOURLY_BASELINE_NAME,
    WEEKDAY_CYCLICAL_NAME,
    WEEKEND_CYCLICAL_NAME,
    CALENDAR_CYCLICAL_NAME,
    CALENDAR_SEASONS_CYCLICAL_NAME,
    CALENDAR_WEATHER_CYCLICAL_NAME,
    CALENDAR_WEATHER_SEASONS_CYCLICAL_NAME,
    RANDOM_FOREST_MODEL_FAMILY,
    RF_CALENDAR_FEATURES_NAME,
    RF_CALENDAR_WEATHER_FEATURES_NAME,
    RF_CALENDAR_SEASONS_FEATURES_NAME,
    RF_RESULT_NAMES,
    CATEGORICAL_FEATURES,
    CALENDAR_FEATURES_WITHOUT_SEASONS,
    CALENDAR_FEATURES_WITH_SEASONS,
    WEATHER_FEATURES,
    fit_hourly_baseline,
    predict_hourly_baseline,
    fit_weather_model_with_seasons,
    predict_weather_model_with_seasons,
)


ROOT = Path(__file__).resolve().parent.parent
SRC = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DATA_PATH = SRC / "data" / "SeoulBikeData.csv"

LINEAR_MODELS = [
    HOURLY_BASELINE_NAME,
    WEEKDAY_CYCLICAL_NAME,
    WEEKEND_CYCLICAL_NAME,
    CALENDAR_CYCLICAL_NAME,
    CALENDAR_SEASONS_CYCLICAL_NAME,
    CALENDAR_WEATHER_CYCLICAL_NAME,
    CALENDAR_WEATHER_SEASONS_CYCLICAL_NAME,
]

RF_FEATURES = [
    RF_CALENDAR_FEATURES_NAME,
    RF_CALENDAR_WEATHER_FEATURES_NAME,
    RF_CALENDAR_SEASONS_FEATURES_NAME,
]


def reduction(old, new):
    return (old - new) / old * 100


def select_linear_models(linear):
    return (
        linear
        .set_index("Model")
        .loc[LINEAR_MODELS]
        .reset_index()
    )


def combine_results(linear, validation_size):
    rf = pd.read_csv(RESULTS / "rf_results.csv")
    rf = rf.loc[
        (rf["Model"] == RANDOM_FOREST_MODEL_FAMILY)
        & rf["Features"].isin(RF_FEATURES),
        ["Features", "MAE", "RMSE"],
    ]
    rf["Model"] = rf.pop("Features").map(RF_RESULT_NAMES)
    rf["Family"] = "Cyclical random forest regression"
    rf["Validation Observations"] = validation_size

    columns = [
        "Model",
        "Family",
        "MAE",
        "RMSE",
        "Validation Observations",
    ]
    table = pd.concat([linear, rf[columns]], ignore_index=True)
    table = table.sort_values("MAE").reset_index(drop=True)
    table.insert(0, "MAE Rank", np.arange(1, len(table) + 1))
    return table


def add_normalized_metrics(table, validation_mean):
    """Add percentage errors and signed percentage changes from the baseline.

    All rows use the full evaluation-set mean and hourly mean baseline. Weekday-
    and weekend-only rows remain subgroup diagnostics: their errors cover
    different observations and are not like-for-like baseline comparisons.
    """
    if not np.isfinite(validation_mean) or validation_mean <= 0:
        raise ValueError("Mean evaluation demand must be finite and positive.")

    table = table.copy()
    baseline = table.loc[table["Model"] == HOURLY_BASELINE_NAME]
    if len(baseline) != 1:
        raise ValueError("Expected exactly one hourly mean baseline row.")

    for metric in ("MAE", "RMSE"):
        normalized_column = f"Normalized {metric} (%)"
        table[normalized_column] = 100 * table[metric] / validation_mean
        baseline_normalized = (
            100 * baseline.iloc[0][metric] / validation_mean
        )
        # Relative change, not a percentage-point difference. Negative is better.
        # A zero baseline error makes relative percentage changes undefined.
        if not np.isfinite(baseline_normalized) or baseline_normalized < 0:
            raise ValueError(f"Baseline {metric} must be finite and nonnegative.")
        table[f"Normalized {metric} Change vs Baseline (%)"] = (
            100 * (table[normalized_column] - baseline_normalized)
            / baseline_normalized
            if baseline_normalized > 0
            else np.nan
        )

    return table


def examination_test_set(experiment=None):
    """Evaluate only the three selected models on the reserved November data.

    Refit the calendar/weather/seasons linear model and the calendar/seasons
    and calendar/weather forests on the original training period. Reuse saved
    forest hyperparameters without tuning on November. The hourly baseline is
    evaluated only to compute relative changes and is excluded from the CSV.
    """
    if experiment is None:
        experiment = BikeDemandExperiment(DATA_PATH)
    train = experiment.train
    test = experiment.test
    if test.empty:
        raise ValueError("The reserved test set is empty.")

    rows = []

    def record(model_name, family, data, predictions):
        mae, rmse = calculate_metrics(data[TARGET], predictions)
        rows.append({
            "Model": model_name,
            "Family": family,
            "MAE": mae,
            "RMSE": rmse,
            "Test Observations": len(data),
        })

    baseline = fit_hourly_baseline(train)
    record(
        HOURLY_BASELINE_NAME,
        "Baseline",
        test,
        predict_hourly_baseline(baseline, test),
    )

    linear_model = fit_weather_model_with_seasons(train)
    record(
        CALENDAR_WEATHER_SEASONS_CYCLICAL_NAME,
        "Cyclical linear regression",
        test,
        predict_weather_model_with_seasons(linear_model, test),
    )

    rf_results = pd.read_csv(RESULTS / "rf_results.csv")
    feature_sets = {
        RF_CALENDAR_WEATHER_FEATURES_NAME:
            CALENDAR_FEATURES_WITHOUT_SEASONS + WEATHER_FEATURES,
        RF_CALENDAR_SEASONS_FEATURES_NAME: CALENDAR_FEATURES_WITH_SEASONS,
    }
    for feature_name, features in feature_sets.items():
        saved = rf_results.loc[
            (rf_results["Model"] == RANDOM_FOREST_MODEL_FAMILY)
            & (rf_results["Features"] == feature_name)
        ]
        if len(saved) != 1:
            raise ValueError(f"Expected one saved forest configuration: {feature_name}")
        params = saved.iloc[0]
        categorical = [c for c in CATEGORICAL_FEATURES if c in features]
        x_train = pd.get_dummies(train[features], columns=categorical)
        x_test = pd.get_dummies(test[features], columns=categorical).reindex(
            columns=x_train.columns, fill_value=0,
        )
        # Match the fitting settings in random_forest.py; do not rerun tuning.
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            max_depth=(
                None if pd.isna(params["max_depth"])
                else int(params["max_depth"])
            ),
            max_features=float(params["max_features"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
        )
        model.fit(x_train, train[TARGET])
        record(
            RF_RESULT_NAMES[feature_name],
            "Cyclical random forest regression",
            test,
            model.predict(x_test),
        )

    table = add_normalized_metrics(pd.DataFrame(rows), test[TARGET].mean())
    # Keep the baseline internal; rank and export only the selected models.
    table = table.loc[table["Model"] != HOURLY_BASELINE_NAME]
    table = table.sort_values("MAE").reset_index(drop=True)
    table.insert(0, "MAE Rank", np.arange(1, len(table) + 1))
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "model_comparison_test.csv", index=False)
    return table


def plot_comparison(table):
    table = table.sort_values("MAE")
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(y - 0.18, table["MAE"], 0.36, label="MAE")
    ax.barh(y + 0.18, table["RMSE"], 0.36, label="RMSE")
    ax.set_yticks(y, table["Model"])
    ax.set_xlabel("Prediction error (bikes per hour; lower is better)")
    ax.set_title("October 2018 Validation Performance")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        FIGURES / "model_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_weather_value(linear):
    lookup = linear.set_index("Model")
    pairs = [
        (
            "Without seasons",
            CALENDAR_CYCLICAL_NAME,
            CALENDAR_WEATHER_CYCLICAL_NAME,
        ),
        (
            "With seasons",
            CALENDAR_SEASONS_CYCLICAL_NAME,
            CALENDAR_WEATHER_SEASONS_CYCLICAL_NAME,
        ),
    ]

    labels, maes, rmses = [], [], []
    for label, calendar, weather in pairs:
        labels.append(label)
        maes.append(
            reduction(
                lookup.loc[calendar, "MAE"],
                lookup.loc[weather, "MAE"],
            )
        )
        rmses.append(
            reduction(
                lookup.loc[calendar, "RMSE"],
                lookup.loc[weather, "RMSE"],
            )
        )

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 6))
    mae_bars = ax.bar(
        x - 0.17,
        maes,
        0.34,
        label="MAE reduction",
    )
    rmse_bars = ax.bar(
        x + 0.17,
        rmses,
        0.34,
        label="RMSE reduction",
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Error reduction after adding weather (%)")
    ax.set_title("Value of Weather Information on October Validation Data")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(mae_bars, fmt="%.2f%%", padding=3)
    ax.bar_label(rmse_bars, fmt="%.2f%%", padding=3)
    fig.tight_layout()
    fig.savefig(
        FIGURES / "weather_error_reduction.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_week(validation, predictions):
    mask = (
        (validation["Timestamp"] >= "2018-10-15")
        & (validation["Timestamp"] < "2018-10-22")
    )
    selected = [
        HOURLY_BASELINE_NAME,
        CALENDAR_WEATHER_SEASONS_CYCLICAL_NAME,
    ]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(
        validation.loc[mask, "Timestamp"],
        validation.loc[mask, TARGET],
        label="Actual",
        color="black",
        linewidth=2,
    )
    for label in selected:
        ax.plot(
            validation.loc[mask, "Timestamp"],
            predictions[label][mask.to_numpy()],
            label=label,
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Rented bike count")
    ax.set_title("Actual and Predicted Demand, 15-21 October 2018")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(
        FIGURES / "october_prediction_week.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    experiment = BikeDemandExperiment(DATA_PATH)
    linear_all, predictions = experiment.run_linear_models()
    linear = select_linear_models(linear_all)
    comparison = combine_results(
        linear,
        len(experiment.validation),
    )

    validation_mean = experiment.y_validation.mean()
    comparison = add_normalized_metrics(comparison, validation_mean)
    linear = add_normalized_metrics(linear, validation_mean)

    comparison.to_csv(
        RESULTS / "model_comparison.csv",
        index=False,
    )
    linear.to_csv(
        RESULTS / "linear_model_results.csv",
        index=False,
    )

    plot_comparison(comparison)
    plot_weather_value(linear)
    plot_week(experiment.validation, predictions)

    print(comparison.round(2).to_string(index=False))
    test_comparison = examination_test_set(experiment)
    print("\nNovember 2018 test performance")
    print(test_comparison.round(2).to_string(index=False))
    print(f"\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
