import argparse
import numpy as np
from pathlib import Path

import pandas as pd
import yaml
from src.evaluation import evaluate_predictions

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/feature_experiments.yaml"


def validate_feature_results(experiment_id):
    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)

    experiment = config["feature_experiments"][experiment_id]
    feature_name = experiment["feature"]
    periods = experiment["periods"]
    horizons = config["targets"]["horizons"]
    models = config["models"]
    windows = config["splitting"]["window_types"]

    results_dir = ROOT / config["results"]["path"]
    output_dir = results_dir / f"{experiment_id}_{feature_name}"

    baseline = pd.read_csv(
        results_dir / "baseline_predictions.csv"
    )

    baseline = baseline[
        baseline["window_type"].isin(windows)
    ]

    total_metrics = 0
    total_predictions = 0
    total_summaries = 0

    print(f"\n===== {experiment_id}: RESULTS VALIDATION =====\n")

    for period in periods:
        feature = f"{feature_name}_{period}"

        metrics = pd.read_csv(
            output_dir / f"{feature}_metrics.csv"
        )

        predictions = pd.read_csv(
            output_dir / f"{feature}_predictions.csv"
        )

        summary = pd.read_csv(
            output_dir / f"{feature}_summary.csv"
        )

        expected_metrics = (
            len(baseline[["horizon_days", "window_type", "block_id"]].drop_duplicates())
            * len(models)
        )

        expected_predictions = len(baseline) * len(models)

        expected_summaries = (
            len(horizons)
            * len(models)
            * len(windows)
        )

        assert len(metrics) == expected_metrics, feature
        assert len(predictions) == expected_predictions, feature
        assert len(summary) == expected_summaries, feature

        assert not metrics.duplicated(
            subset=[
                "model",
                "horizon_days",
                "window_type",
                "block_id"
            ]
        ).any(), feature

        assert not predictions.duplicated(
            subset=[
                "model",
                "horizon_days",
                "window_type",
                "decision_time"
            ]
        ).any(), feature

        assert not summary.duplicated(
            subset=[
                "model",
                "horizon_days",
                "window_type"
            ]
        ).any(), feature

        assert predictions["y_true"].isin([0, 1]).all()
        assert predictions["y_pred"].isin([0, 1]).all()
        assert np.isfinite(predictions["score"]).all()

        alignment_columns = [
            "horizon_days",
            "window_type",
            "block_id",
            "decision_time",
            "target_time",
            "y_true"
        ]

        reference = baseline[alignment_columns].sort_values(
            alignment_columns
        ).reset_index(drop=True)

        for model in models:
            actual = predictions.loc[
                predictions["model"] == model,
                alignment_columns
            ].sort_values(
                alignment_columns
            ).reset_index(drop=True)

            pd.testing.assert_frame_equal(
                reference,
                actual,
                check_dtype=False
            )

        total_metrics += len(metrics)
        total_predictions += len(predictions)
        total_summaries += len(summary)

        print(
            f"{feature:<20} | "
            f"Metrics: {len(metrics):>4} | "
            f"Predictions: {len(predictions):>6} | "
            f"Summaries: {len(summary):>2} | PASS"
        )

    print("\n===== VALIDATION COMPLETED =====")
    print("Validated files:", len(periods) * 3)
    print("Total evaluations:", total_metrics)
    print("Total predictions:", total_predictions)
    print("Total summaries:", total_summaries)


def analyze_feature_results(experiment_id):
    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)

    experiment = config["feature_experiments"][experiment_id]
    feature_name = experiment["feature"]
    periods = experiment["periods"]
    windows = config["splitting"]["window_types"]

    results_dir = ROOT / config["results"]["path"]
    output_dir = results_dir / f"{experiment_id}_{feature_name}"

    summaries = []

    for period in periods:
        feature = f"{feature_name}_{period}"

        summary = pd.read_csv(
            output_dir / f"{feature}_summary.csv"
        )

        summaries.append(summary)

    results = pd.concat(summaries, ignore_index=True)

    baseline = pd.read_csv(
        results_dir / "baseline_summary.csv"
    )

    baseline = baseline[
        baseline["window_type"].isin(windows)
    ]

    baseline = baseline[
        [
            "horizon_days",
            "window_type",
            "accuracy",
            "balanced_accuracy",
            "roc_auc"
        ]
    ].rename(
        columns={
            "accuracy": "baseline_accuracy",
            "balanced_accuracy": "baseline_ba",
            "roc_auc": "baseline_auc"
        }
    )

    results = results.merge(
        baseline,
        on=["horizon_days", "window_type"],
        how="left",
        validate="many_to_one"
    )

    assert results["baseline_ba"].notna().all()
    assert results["balanced_accuracy"].notna().all()

    results["ba_gain_pp"] = (
        results["balanced_accuracy"]
        - results["baseline_ba"]
    ) * 100

    results["accuracy_gain_pp"] = (
        results["accuracy"]
        - results["baseline_accuracy"]
    ) * 100

    # 1. Overall ranking
    overall = (
        results.groupby("period", as_index=False)
        .agg(
            balanced_accuracy=("balanced_accuracy", "mean"),
            accuracy=("accuracy", "mean"),
            roc_auc=("roc_auc", "mean"),
            f1=("f1", "mean"),
            ba_gain_pp=("ba_gain_pp", "mean")
        )
        .sort_values(
            ["balanced_accuracy", "roc_auc", "period"],
            ascending=[False, False, True]
        )
    )

    # 2. Ranking by model
    by_model = (
        results.groupby(["model", "period"], as_index=False)
        .agg(
            balanced_accuracy=("balanced_accuracy", "mean"),
            accuracy=("accuracy", "mean"),
            roc_auc=("roc_auc", "mean"),
            ba_gain_pp=("ba_gain_pp", "mean")
        )
        .sort_values(
            ["model", "balanced_accuracy", "roc_auc", "period"],
            ascending=[True, False, False, True]
        )
    )

    # 3. Ranking by horizon
    by_horizon = (
        results.groupby(
            ["horizon_days", "period"],
            as_index=False
        )
        .agg(
            balanced_accuracy=("balanced_accuracy", "mean"),
            accuracy=("accuracy", "mean"),
            roc_auc=("roc_auc", "mean"),
            ba_gain_pp=("ba_gain_pp", "mean")
        )
        .sort_values(
            [
                "horizon_days",
                "balanced_accuracy",
                "roc_auc",
                "period"
            ],
            ascending=[True, False, False, True]
        )
    )

    # 4. Ranking by model and horizon
    by_combination = results.sort_values(
        [
            "model",
            "horizon_days",
            "window_type",
            "balanced_accuracy",
            "roc_auc",
            "period"
        ],
        ascending=[True, True, True, False, False, True]
    )

    best_by_model = (
        by_model.groupby("model", sort=False)
        .head(1)
    )

    best_by_horizon = (
        by_horizon.groupby("horizon_days", sort=False)
        .head(1)
    )

    best_by_combination = (
        by_combination.groupby(
            ["model", "horizon_days", "window_type"],
            sort=False
        )
        .head(1)
    )

    # Save analysis results
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "all_results": results,
        "overall_ranking": overall,
        "ranking_by_model": by_model,
        "ranking_by_horizon": by_horizon,
        "ranking_by_combination": by_combination,
        "best_by_model": best_by_model,
        "best_by_horizon": best_by_horizon,
        "best_by_combination": best_by_combination
    }

    for name, table in tables.items():
        table.to_csv(
            analysis_dir / f"{name}.csv",
            index=False
        )

    display_columns = [
        "period",
        "balanced_accuracy",
        "accuracy",
        "roc_auc",
        "ba_gain_pp"
    ]

    print("\n===== OVERALL RANKING =====")
    print(
        overall[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== BEST PERIOD BY MODEL =====")
    print(
        best_by_model[["model"] + display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== BEST PERIOD BY HORIZON =====")
    print(
        best_by_horizon[["horizon_days"] + display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== BEST PERIOD BY MODEL AND HORIZON =====")
    print(
        best_by_combination[
            ["model", "horizon_days"] + display_columns
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n===== ANALYSIS COMPLETED =====")
    print("Saved analysis files:", len(tables))
    print("Results saved to:", analysis_dir)

def analyze_feature_stability(experiment_id):
    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)

    experiment = config["feature_experiments"][experiment_id]
    feature_name = experiment["feature"]
    periods = experiment["periods"]

    results_dir = ROOT / config["results"]["path"]
    output_dir = results_dir / f"{experiment_id}_{feature_name}"
    analysis_dir = output_dir / "analysis"

    analysis_dir.mkdir(parents=True, exist_ok=True)

    yearly_rows = []

    print("\n===== YEARLY STABILITY ANALYSIS =====")

    for period in periods:
        feature = f"{feature_name}_{period}"

        predictions = pd.read_csv(
            output_dir / f"{feature}_predictions.csv",
            parse_dates=["decision_time", "target_time"]
        )

        predictions["year"] = (
            predictions["decision_time"].dt.year
        )

        groups = predictions.groupby(
            [
                "model",
                "horizon_days",
                "window_type",
                "year"
            ]
        )

        for (model, horizon, window, year), group in groups:
            metrics = evaluate_predictions(group)

            yearly_rows.append({
                "feature": feature,
                "period": period,
                "model": model,
                "horizon_days": horizon,
                "window_type": window,
                "year": year,
                **metrics,
                "prediction_up_rate": group["y_pred"].mean()
            })

        print(f"{feature}: Completed")

    yearly = pd.DataFrame(yearly_rows)

    yearly["ba_gain_pp"] = (
        yearly["balanced_accuracy"] - 0.5
    ) * 100

    yearly["above_baseline"] = (
        yearly["balanced_accuracy"]
        .gt(0.5)
        .where(yearly["balanced_accuracy"].notna())
    )

    # Stability for each model, horizon and period
    stability = (
        yearly.groupby(
            [
                "period",
                "model",
                "horizon_days",
                "window_type"
            ],
            as_index=False
        )
        .agg(
            valid_years=("balanced_accuracy", "count"),
            mean_yearly_ba=("balanced_accuracy", "mean"),
            std_yearly_ba=("balanced_accuracy", "std"),
            min_yearly_ba=("balanced_accuracy", "min"),
            max_yearly_ba=("balanced_accuracy", "max"),
            years_above_baseline=("above_baseline", "sum"),
            mean_yearly_auc=("roc_auc", "mean")
        )
    )

    stability["positive_year_rate"] = (
        stability["years_above_baseline"]
        / stability["valid_years"]
    )

    # Add pooled performance from previous analysis
    pooled = pd.read_csv(
        analysis_dir / "all_results.csv"
    )

    pooled = pooled[
        [
            "period",
            "model",
            "horizon_days",
            "window_type",
            "balanced_accuracy",
            "roc_auc"
        ]
    ].rename(columns={
        "balanced_accuracy": "pooled_ba",
        "roc_auc": "pooled_auc"
    })

    stability = stability.merge(
        pooled,
        on=[
            "period",
            "model",
            "horizon_days",
            "window_type"
        ],
        how="left",
        validate="one_to_one"
    )

    assert stability["pooled_ba"].notna().all()

    stability = stability.sort_values(
        ["pooled_ba", "pooled_auc", "period"],
        ascending=[False, False, True]
    )

    # Overall yearly performance for each period
    yearly_overall = (
        yearly.groupby(
            ["period", "year"],
            as_index=False
        )
        .agg(
            balanced_accuracy=("balanced_accuracy", "mean")
        )
    )

    yearly_pivot = yearly_overall.pivot(
        index="period",
        columns="year",
        values="balanced_accuracy"
    )

    yearly_pivot["mean_yearly_ba"] = (
        yearly_pivot.mean(axis=1)
    )

    yearly_pivot = yearly_pivot.sort_values(
        "mean_yearly_ba",
        ascending=False
    )

    # Save results
    yearly.to_csv(
        analysis_dir / "yearly_metrics.csv",
        index=False
    )

    stability.to_csv(
        analysis_dir / "yearly_stability.csv",
        index=False
    )

    yearly_pivot.to_csv(
        analysis_dir / "yearly_overall.csv"
    )

    print("\n===== OVERALL YEARLY PERFORMANCE =====")
    print(yearly_pivot.round(4).to_string())

    columns = [
        "model",
        "horizon_days",
        "period",
        "pooled_ba",
        "mean_yearly_ba",
        "std_yearly_ba",
        "min_yearly_ba",
        "max_yearly_ba",
        "valid_years",
        "years_above_baseline"
    ]

    print("\n===== TOP 15 COMBINATIONS =====")
    print(
        stability[columns]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\n===== MOST CONSISTENT COMBINATIONS =====")

    expected_years = yearly["year"].nunique()
    consistent = stability[
        (stability["valid_years"] == expected_years)
        & (stability["years_above_baseline"] == expected_years)
    ]

    if consistent.empty:
        print(f"No combination exceeded baseline in all {expected_years} years.")
    else:
        print(
            consistent[columns]
            .round(4)
            .to_string(index=False)
        )

    print("\n===== STABILITY ANALYSIS COMPLETED =====")
    print("Yearly evaluations:", len(yearly))
    print("Stability summaries:", len(stability))
    print("Saved analysis files: 3")

if __name__ == "__main__":
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    parser = argparse.ArgumentParser(description="Analyze one feature experiment.")
    parser.add_argument("--experiment", required=True, choices=config["feature_experiments"])
    args = parser.parse_args()

    validate_feature_results(args.experiment)
    analyze_feature_results(args.experiment)
    analyze_feature_stability(args.experiment)
