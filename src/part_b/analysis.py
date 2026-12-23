from pathlib import Path

import pandas as pd
import yaml
from src.evaluation import evaluate_predictions

def load_results():
    with open("configs/config.yaml", "r") as file:
        config = yaml.safe_load(file)

    results_dir = Path(config["part_b"]["results_path"])

    metrics = pd.read_csv(
        results_dir / "walk_forward_metrics.csv"
    )

    predictions_path = results_dir / "walk_forward_predictions.csv"

    if not predictions_path.exists():
        predictions_path = results_dir / "walk_forward_predictions.csv.gz"

    predictions = pd.read_csv(predictions_path)

    for column in ["decision_time", "target_time", "test_start", "test_end"]:
        predictions[column] = pd.to_datetime(
            predictions[column], utc=True
        )

    return metrics, predictions


def validate_alignment(predictions):
    columns = [
        "decision_time",
        "target_time",
        "y_true",
        "block_id",
        "test_start",
        "test_end",
    ]

    expected_models = {
        "naive_bayes",
        "decision_tree",
        "random_forest",
        "xgboost",
        "svm",
        "always_up",
        "train_majority",
        "previous_period",
    }

    print("\n===== Sample Alignment Validation =====")

    for horizon in [1, 7, 30]:
        data = predictions[
            predictions["horizon_days"] == horizon
        ]

        groups = data.groupby(["window_type", "model"])

        expected_groups = {
            (window, model)
            for window in ["expanding", "rolling"]
            for model in expected_models
        }

        if set(groups.groups) != expected_groups:
            raise ValueError(f"Missing or unexpected groups: {horizon}d")

        reference = None

        for (window, model), group in groups:
            samples = (
                group[columns]
                .sort_values("decision_time")
                .reset_index(drop=True)
            )

            if samples["decision_time"].duplicated().any():
                raise ValueError(f"Duplicate samples: {horizon}d {window} {model}")

            if reference is None:
                reference = samples

            elif not reference.equals(samples):
                raise ValueError(
                    f"Alignment failed: {horizon}d "
                    f"{window} {model}"
                )

        print(
            f"{horizon}d: PASSED | "
            f"{len(reference)} samples | "
            f"{len(groups)} aligned groups"
        )


def main():
    metrics, predictions = load_results()

    print("Metrics rows:", len(metrics))
    print("Prediction rows:", len(predictions))

    validate_alignment(predictions)

    print("\n===== Validation Completed =====")

def calculate_overall_metrics(predictions):
    results = []

    groups = predictions.groupby(
        ["horizon_days", "window_type", "model"]
    )

    for (horizon, window, model), group in groups:
        metrics = evaluate_predictions(group)

        results.append({
            "horizon_days": horizon,
            "window_type": window,
            "model": model,
            **metrics,
        })

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        ["horizon_days", "window_type", "f1"],
        ascending=[True, True, False]
    ).reset_index(drop=True)

    return summary

def calculate_yearly_metrics(predictions):
    data = predictions.copy()
    data["year"] = data["decision_time"].dt.year

    results = []

    groups = data.groupby(
        ["year", "horizon_days", "window_type", "model"]
    )

    for (year, horizon, window, model), group in groups:
        metrics = evaluate_predictions(group)

        results.append({
            "year": year,
            "horizon_days": horizon,
            "window_type": window,
            "model": model,
            "actual_up_rate": group["y_true"].mean(),
            "predicted_up_rate": group["y_pred"].mean(),
            **metrics,
        })

    return pd.DataFrame(results)

def calculate_prediction_bias(predictions):
    summary = predictions.groupby(
        ["horizon_days", "window_type", "model"]
    ).agg(
        samples=("y_true", "size"),
        actual_up_rate=("y_true", "mean"),
        predicted_up_rate=("y_pred", "mean"),
    ).reset_index()

    summary["prediction_bias"] = (
        summary["predicted_up_rate"]
        - summary["actual_up_rate"]
    )

    return summary

def main():
    metrics, predictions = load_results()

    print("Metrics rows:", len(metrics))
    print("Prediction rows:", len(predictions))

    validate_alignment(predictions)

    summary = calculate_overall_metrics(predictions)

    with open("configs/config.yaml", "r") as file:
        config = yaml.safe_load(file)

    results_dir = Path(config["part_b"]["results_path"])

    summary.to_csv(
        results_dir / "overall_metrics.csv",
        index=False
    )
    yearly = calculate_yearly_metrics(predictions)

    yearly.to_csv(
        results_dir / "yearly_metrics.csv",
        index=False
    )

    bias = calculate_prediction_bias(predictions)

    bias.to_csv(
        results_dir / "prediction_bias.csv",
        index=False
    )

    print("\n===== Prediction Bias =====")
    print(bias.round(4).to_string(index=False))

    print("\nYearly evaluations:", len(yearly))
    print("Diagnostic results saved successfully.")

    print("\n===== Overall Performance =====")

    print(summary[
        [
            "horizon_days",
            "window_type",
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
        ]
    ].round(4).to_string(index=False))

    print("\nTotal evaluations:", len(summary))
    print("Overall metrics saved successfully.")


if __name__ == "__main__":
    main()