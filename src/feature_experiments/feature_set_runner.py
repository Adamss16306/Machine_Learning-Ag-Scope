"""Evaluate combinations of previously screened features."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from src.models import make_pipeline
from src.preprocessing import make_preprocessor
from src.feature_experiments.schedule import build_schedule

from src.feature_experiments.runner import (
    ROOT,
    load_config,
    prepare_data,
)

from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_blocks,
    walk_forward_split,
)

from src.evaluation import (
    prediction_frame,
    evaluate_predictions,
)


SETS_CONFIG_PATH = ROOT / "configs" / "feature_sets.yaml"


def load_feature_sets():
    """Load the configured feature combinations."""

    with SETS_CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)["feature_sets"]


def resolve_features(config, features):
    """Find the original settings for each selected feature."""

    if not features or len(features) != len(set(features)):
        raise ValueError("Feature set must be non-empty and unique.")

    available = {}

    for settings in config["feature_experiments"].values():
        name = settings["feature"]

        for period in settings["periods"]:
            available[f"{name}_{period}"] = {
                "feature_name": name,
                "period": period,
                "warmup_bars": settings["warmup_bars"],
            }

    missing = set(features) - set(available)

    if missing:
        raise ValueError(f"Unknown features: {sorted(missing)}")

    return {
        feature: available[feature]
        for feature in features
    }


def prepare_feature_set(config, features):
    """Build and align all features in a selected combination."""

    settings = resolve_features(config, features)

    reference = None
    feature_values = {}

    for feature, details in settings.items():

        print(f"\nBuilding feature: {feature}")

        data = prepare_data(
            config,
            return_period=details["period"],
            feature_name=details["feature_name"],
            warmup_bars=details["warmup_bars"],
        )

        values = data[feature].reset_index(drop=True)
        base = data.drop(columns=[feature]).reset_index(drop=True)

        # Each feature must use the same candles and targets.
        if reference is None:
            reference = base.copy()
        else:
            pd.testing.assert_frame_equal(reference, base)

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid values in {feature}.")

        feature_values[feature] = values

    # Preserve the original data and label columns.
    result = reference.copy()

    for feature, values in feature_values.items():
        result[feature] = values

    return result


def check_baseline_alignment(reference, test):
    """Verify that test observations match the original baseline."""

    expected = reference[
        ["decision_time", "target_time", "y_true"]
    ].reset_index(drop=True)

    actual = test[
        ["decision_time", "target_time", "y"]
    ].rename(
        columns={"y": "y_true"}
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
    )


def summarize_predictions(predictions, baseline, yearly=False):
    """Calculate pooled or yearly metrics from predictions."""

    predictions = predictions.copy()
    baseline = baseline.copy()

    keys = ["horizon_days", "window_type"]

    if yearly:
        predictions["year"] = (
            predictions["decision_time"].dt.year
        )

        baseline["year"] = (
            baseline["decision_time"].dt.year
        )

        keys.append("year")

    baseline_results = {}

    for group_key, group in baseline.groupby(keys):
        baseline_results[group_key] = evaluate_predictions(group)

    rows = []

    for group_key, group in predictions.groupby(
        ["model", *keys]
    ):

        model = group_key[0]
        reference = baseline_results[group_key[1:]]

        metrics = evaluate_predictions(group)

        rows.append({
            "model": model,
            **dict(zip(keys, group_key[1:])),
            **metrics,
            "prediction_up_rate": group["y_pred"].mean(),
            "baseline_accuracy": reference["accuracy"],
            "baseline_ba": reference["balanced_accuracy"],
            "baseline_auc": reference["roc_auc"],
            "ba_gain_pp": 100 * (
                metrics["balanced_accuracy"]
                - reference["balanced_accuracy"]
            ),
            "accuracy_gain_pp": 100 * (
                metrics["accuracy"]
                - reference["accuracy"]
            ),
        })

    return pd.DataFrame(rows)


def run_feature_set(set_name, config=None):
    """Train and evaluate one configured feature combination."""

    if config is None:
        config = load_config()
    feature_sets = load_feature_sets()
    features = feature_sets[set_name]["features"]

    settings = config["splitting"]
    phase = config.get("active_phase", "screening")
    screening = config["experiments"][phase]

    horizons = config["targets"]["horizons"]
    models = config["models"]
    window_types = settings["window_types"]

    if config["training"]["hyperparameter_tuning"]:
        raise ValueError(
            "Feature set screening must run without tuning."
        )

    end_date = pd.to_datetime(
        screening["end_date"],
        utc=True,
    )

    final_start = end_date - pd.DateOffset(
        months=settings["test_months"]
    )

    blocks = walk_forward_blocks(
        first_test_date=screening["start_date"],
        end_test_date=end_date,
        final_test_start=final_start,
        test_months=settings["test_months"],
        step_months=settings["step_months"],
    )

    results_dir = ROOT / config["results"]["path"]

    output_dir = (
        results_dir / "feature_sets" / set_name
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Results directory already exists: {output_dir}"
        )

    baseline = pd.read_csv(
        results_dir / "baseline_predictions.csv",
        parse_dates=["decision_time", "target_time"],
    )

    # Keep only the window types used in the current experiment.
    baseline = baseline[
        baseline["window_type"].isin(window_types)
    ].copy()

    data = prepare_feature_set(config, features)

    schedule, skipped, calendar = build_schedule(
        config, data, blocks
    )

    scheduled_fits = (
            len(horizons)
            * len(models)
            * len(blocks)
            * len(window_types)
    )

    total = (
            sum(len(items) for items in schedule.values())
            * len(models)
            * len(window_types)
    )

    # Verify baseline coverage before training.
    expected_baseline_rows = (
            len(calendar) * len(window_types)
    )

    if len(baseline) != expected_baseline_rows:
        raise RuntimeError(
            "Baseline does not match the evaluation calendar."
        )

    completed = 0
    start_time = perf_counter()

    print(f"\n===== FEATURE SET: {set_name} =====")
    print("Features:", features)
    print("Feature count:", len(features))
    print("Monthly blocks:", len(blocks))
    print("Planned fits:", total)


    metric_rows = []
    prediction_tables = []

    for horizon in horizons:

        frame = horizon_frame(data, horizon)

        for block_id, test_start, test_end in schedule[horizon]:

            for window_type in window_types:

                train, test, info = walk_forward_split(
                    frame=frame,
                    test_start=test_start,
                    test_end=test_end,
                    window_type=window_type,
                    start_date=settings["start_date"],
                    rolling_months=settings["rolling_months"],
                )

                reference = baseline[
                    (baseline["horizon_days"] == horizon)
                    & (baseline["block_id"] == block_id)
                    & (baseline["window_type"] == window_type)
                ]

                check_baseline_alignment(reference, test)

                X_train = train[features]
                y_train = train["y"]
                X_test = test[features]

                for model_name in models:

                    fit_start = perf_counter()

                    pipeline = make_pipeline(
                        model_name,
                        random_state=config["project"]["random_state"],
                    )

                    # Use all selected features as numerical inputs.
                    pipeline.set_params(
                        prep=make_preprocessor(features, [])
                    )

                    pipeline.fit(X_train, y_train)

                    training_seconds = perf_counter() - fit_start

                    predicted = pipeline.predict(X_test)

                    if hasattr(pipeline, "decision_function"):

                        scores = pipeline.decision_function(X_test)
                        score_type = "decision_function"

                    else:

                        scores = pipeline.predict_proba(X_test)[:, 1]
                        score_type = "probability"

                    predictions = prediction_frame(
                        frame=test,
                        predicted=predicted,
                        scores=scores,
                        model=model_name,
                        horizon=horizon,
                        score_type=score_type,
                    )

                    predictions["feature_set"] = set_name
                    predictions["block_id"] = block_id
                    predictions["window_type"] = window_type
                    predictions["test_start"] = test_start
                    predictions["test_end"] = test_end

                    metrics = evaluate_predictions(predictions)

                    metric_rows.append({
                        "feature_set": set_name,
                        "model": model_name,
                        "horizon_days": horizon,
                        "block_id": block_id,
                        **info,
                        **metrics,
                        "prediction_up_rate": predicted.mean(),
                        "training_seconds": training_seconds,
                    })

                    prediction_tables.append(predictions)

                    completed += 1

                    elapsed = perf_counter() - start_time

                    remaining = (
                        elapsed / completed
                    ) * (total - completed)

                    print(
                        f"[{completed}/{total}] "
                        f"{set_name} | "
                        f"{model_name} | "
                        f"{horizon}d | "
                        f"Block={block_id} | "
                        f"BA={metrics['balanced_accuracy']:.4f} | "
                        f"ETA={remaining / 60:.1f}m"
                    )

    metrics_df = pd.DataFrame(metric_rows)

    predictions_df = pd.concat(
        prediction_tables,
        ignore_index=True,
    )

    # Verify result completeness.
    if completed != total or len(metrics_df) != total:
        raise RuntimeError("Incomplete model evaluations.")

    expected_predictions = len(baseline) * len(models)

    if len(predictions_df) != expected_predictions:
        raise RuntimeError("Unexpected prediction count.")

    if predictions_df.duplicated(
        subset=[
            "model",
            "horizon_days",
            "window_type",
            "decision_time",
        ]
    ).any():
        raise RuntimeError("Duplicate predictions.")

    summary_df = summarize_predictions(
        predictions_df,
        baseline,
    )

    yearly_df = summarize_predictions(
        predictions_df,
        baseline,
        yearly=True,
    )

    elapsed = perf_counter() - start_time

    # Create a new output directory without overwriting previous runs.
    output_dir.mkdir(parents=True, exist_ok=False)

    metrics_df.to_csv(
        output_dir / "monthly_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        output_dir / "pooled_summary.csv",
        index=False,
    )

    yearly_df.to_csv(
        output_dir / "yearly_metrics.csv",
        index=False,
    )

    manifest = {
        "feature_set": set_name,
        "features": features,
        "feature_count": len(features),
        "completed_fits": completed,
        "prediction_count": len(predictions_df),
        "runtime_minutes": elapsed / 60,
        "config": config,
        "phase": config.get("active_phase", "screening"),
        "window_types": window_types,
        "scheduled_fits": scheduled_fits,
        "skipped_fits": scheduled_fits - completed,
        "skipped_blocks": skipped,
        "calendar_rows": len(calendar),
        "train_only_preprocessing": True,
    }

    with (output_dir / "manifest.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2, default=str)

    print("\n===== POOLED RESULTS =====")

    print(
        summary_df[
            [
                "model",
                "horizon_days",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "ba_gain_pp",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n===== OVERALL RESULTS =====")

    print(
        summary_df[
            ["accuracy", "balanced_accuracy", "roc_auc", "f1"]
        ].mean().round(4).to_string()
    )

    print("\n===== EXPERIMENT COMPLETED =====")
    print("Completed fits:", completed)
    print("Total predictions:", len(predictions_df))
    print(f"Total runtime: {elapsed / 60:.2f} minutes")
    print("Results saved to:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate a selected feature combination."
    )

    parser.add_argument(
        "--feature-set",
        required=True,
        choices=list(load_feature_sets()),
    )

    args = parser.parse_args()

    run_feature_set(args.feature_set)