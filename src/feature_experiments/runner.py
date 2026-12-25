"""Run isolated feature engineering experiments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import json

from src.feature_experiments.schedule import build_schedule

from time import perf_counter

from src.models import make_pipeline
from src.preprocessing import make_preprocessor
from src.feature_experiments.features import build_feature

from src.preprocessing import clean_data, validate_data
from src.target_engineering import add_targets

from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_blocks,
    walk_forward_split,
)

from src.evaluation import (
    prediction_frame,
    evaluate_predictions,
)


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT / "configs" / "feature_experiments.yaml"
)


def load_config():
    """Read feature experiment settings."""

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)



def prepare_data(
    config,
    return_period=None,
    *,
    feature_name="simple_return",
    warmup_bars=None,
):
    """Prepare candles with historical warm-up and targets."""

    data_path = ROOT / config["data"]["path"]

    df = pd.read_csv(data_path)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        unit=config["data"]["timestamp_unit"],
        utc=True,
    )

    start = pd.to_datetime(
        config["splitting"]["start_date"],
        utc=True,
    )

    phase = config.get("active_phase", "screening")

    cutoff = pd.to_datetime(
        config["experiments"][phase]["end_date"],
        utc=True,
    )

    warmup = (
        config["features"]["warmup_bars"]
        if warmup_bars is None
        else warmup_bars
    )

    # Keep historical data up to the active phase cutoff.
    df = df.loc[
        df["timestamp"] + pd.Timedelta(hours=4) < cutoff
    ].copy()

    df = clean_data(df)
    validate_data(df)

    decision_times = (
        df["timestamp"] + pd.Timedelta(hours=4)
    )

    # Historical candles for feature calculations.
    history = df.loc[
        decision_times < start
    ].tail(warmup)

    if len(history) < warmup:
        raise ValueError("Insufficient historical warm-up data.")

    # Main experiment data.
    main_data = df.loc[
        decision_times >= start
    ]

    df = pd.concat(
        [history, main_data],
        ignore_index=True,
    )

    df = add_targets(
        df,
        horizons=config["targets"]["horizons"],
        bar_duration="4h",
    )

    if return_period is not None:
        df = build_feature(
            df,
            feature_name=feature_name,
            period=return_period,
        )

    df = df.loc[
        df["decision_time"] >= start
    ].reset_index(drop=True)

    if return_period is not None:
        feature = f"{feature_name}_{return_period}"

        if not np.isfinite(df[feature]).all():
            raise ValueError(
                f"Invalid values in {feature}."
            )
    print("Historical warm-up bars:", len(history))
    print("Eligible experiment rows:", len(df))
    print("First decision time:", df["decision_time"].min())
    print("Last decision time:", df["decision_time"].max())

    return df



def always_up_predictions(test, horizon):
    """Predict UP for every eligible test observation."""

    predicted = np.ones(len(test), dtype=int)
    scores = predicted.astype(float)

    return prediction_frame(
        frame=test,
        predicted=predicted,
        scores=scores,
        model="always_up",
        horizon=horizon,
        score_type="binary_signal",
    )


def run_baseline(config=None):
    """Evaluate E00 using purged walk-forward splits."""

    if config is None:
        config = load_config()
    data = prepare_data(config)

    settings = config["splitting"]
    phase = config.get("active_phase", "screening")
    screening = config["experiments"][phase]

    end_date = pd.to_datetime(
        screening["end_date"],
        utc=True,
    )

    # Keep the final screening block monthly as well.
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

    output_dir = ROOT / config["results"]["path"]
    output_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    prediction_tables = []

    horizons = config["targets"]["horizons"]
    window_types = settings["window_types"]

    schedule, skipped, calendar = build_schedule(
        config, data, blocks
    )

    total = (
            sum(len(items) for items in schedule.values())
            * len(window_types)
    )

    completed = 0

    print("\n===== E00: ALWAYS UP BASELINE =====")
    print("Eligible data rows:", len(data))
    print("Monthly blocks:", len(blocks))
    print("Planned evaluations:", total)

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

                predictions = always_up_predictions(
                    test, horizon
                )

                predictions["experiment"] = "E00"
                predictions["block_id"] = block_id
                predictions["window_type"] = window_type
                predictions["test_start"] = test_start
                predictions["test_end"] = test_end

                metrics = evaluate_predictions(predictions)

                metric_rows.append({
                    "experiment": "E00",
                    "model": "always_up",
                    "horizon_days": horizon,
                    "block_id": block_id,
                    **info,
                    **metrics,
                })

                prediction_tables.append(predictions)

                completed += 1

                print(
                    f"[{completed}/{total}] "
                    f"Horizon={horizon}d | "
                    f"Block={block_id} | "
                    f"{window_type} | "
                    f"Accuracy={metrics['accuracy']:.4f}"
                )

    metrics_df = pd.DataFrame(metric_rows)

    predictions_df = pd.concat(
        prediction_tables,
        ignore_index=True,
    )

    if len(metrics_df) != total:
        raise RuntimeError("Incomplete baseline evaluations.")

    if predictions_df.duplicated(
        subset=[
            "horizon_days",
            "window_type",
            "decision_time",
        ]
    ).any():
        raise RuntimeError("Duplicate test predictions.")

    summary_rows = []

    for (horizon, window), group in predictions_df.groupby(
        ["horizon_days", "window_type"]
    ):

        summary_rows.append({
            "experiment": "E00",
            "model": "always_up",
            "horizon_days": horizon,
            "window_type": window,
            **evaluate_predictions(group),
            "prediction_up_rate": group["y_pred"].mean(),
        })

    summary_df = pd.DataFrame(summary_rows)

    metrics_df.to_csv(
        output_dir / "baseline_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        output_dir / "baseline_predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        output_dir / "baseline_summary.csv",
        index=False,
    )

    if config.get("active_phase") == "validation":

        calendar.to_csv(
            output_dir / "split_calendar.csv",
            index=False,
        )

        manifest = {
            "phase": "validation",
            "window_types": window_types,
            "scheduled_evaluations": (
                len(horizons)
                * len(blocks)
                * len(window_types)
            ),
            "completed_evaluations": completed,
            "skipped_blocks": skipped,
            "calendar_rows": len(calendar),
            "prediction_count": len(predictions_df),
            "config": config,
        }

        with (output_dir / "baseline_manifest.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                manifest,
                file,
                indent=2,
                default=str,
            )

    print("\n===== BASELINE SUMMARY =====")

    columns = [
        "horizon_days",
        "window_type",
        "n_rows",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "prediction_up_rate",
    ]

    print(
        summary_df[columns]
        .round(4)
        .to_string(index=False)
    )

def run_simple_return_pilot():

    config = load_config()

    period = 1
    feature = f"simple_return_{period}"

    data = prepare_data(
        config,
        return_period=period,
    )

    settings = config["splitting"]

    test_start = pd.to_datetime(
        settings["first_test_date"],
        utc=True,
    )

    test_end = test_start + pd.DateOffset(
        months=settings["test_months"]
    )

    models = config["models"]
    horizons = config["targets"]["horizons"]

    total = len(models) * len(horizons)
    completed = 0

    metric_rows = []
    prediction_tables = []

    start_time = perf_counter()

    print("\n===== E01: SIMPLE RETURN PILOT =====")
    print("Feature:", feature)
    print("Window: rolling")
    print("Test start:", test_start)
    print("Test end:", test_end)
    print("Planned fits:", total)

    for horizon in horizons:

        frame = horizon_frame(data, horizon)

        train, test, info = walk_forward_split(
            frame=frame,
            test_start=test_start,
            test_end=test_end,
            window_type="rolling",
            start_date=settings["start_date"],
            rolling_months=settings["rolling_months"],
        )

        X_train = train[[feature]]
        y_train = train["y"]

        X_test = test[[feature]]

        for model_name in models:

            fit_start = perf_counter()

            pipeline = make_pipeline(
                model_name,
                random_state=config["project"]["random_state"],
            )

            pipeline.set_params(
                prep=make_preprocessor(
                    [feature],
                    [],
                )
            )

            pipeline.fit(X_train, y_train)

            training_seconds = (
                perf_counter() - fit_start
            )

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

            predictions["experiment"] = "E01"
            predictions["feature"] = feature
            predictions["period"] = period
            predictions["block_id"] = 1
            predictions["window_type"] = "rolling"
            predictions["test_start"] = test_start
            predictions["test_end"] = test_end

            metrics = evaluate_predictions(predictions)

            metric_rows.append({
                "experiment": "E01",
                "feature": feature,
                "period": period,
                "model": model_name,
                "horizon_days": horizon,
                "block_id": 1,
                **info,
                **metrics,
                "prediction_up_rate": predicted.mean(),
                "training_seconds": training_seconds,
            })

            prediction_tables.append(predictions)

            completed += 1

            print(
                f"[{completed}/{total}] "
                f"{model_name} | "
                f"{horizon}d | "
                f"ACC={metrics['accuracy']:.4f} | "
                f"BA={metrics['balanced_accuracy']:.4f} | "
                f"Time={training_seconds:.2f}s"
            )

    metrics_df = pd.DataFrame(metric_rows)

    predictions_df = pd.concat(
        prediction_tables,
        ignore_index=True,
    )

    output_dir = (
        ROOT / config["results"]["path"] / "pilot"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_df.to_csv(
        output_dir / "simple_return_1_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        output_dir / "simple_return_1_predictions.csv",
        index=False,
    )

    elapsed = perf_counter() - start_time

    print("\n===== PILOT SUMMARY =====")

    columns = [
        "model",
        "horizon_days",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "prediction_up_rate",
        "training_seconds",
    ]

    print(
        metrics_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nCompleted fits:", completed)
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Results saved to:", output_dir)


def run_feature_experiment(experiment_id):
    """Evaluate all configured periods for one feature."""

    config = load_config()
    settings = config["splitting"]
    screening = config["experiments"]["screening"]

    experiment = config["feature_experiments"][experiment_id]
    feature_name = experiment["feature"]
    periods = experiment["periods"]
    horizons = config["targets"]["horizons"]
    models = config["models"]
    window_types = settings["window_types"]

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

    output_dir = results_dir / f"{experiment_id}_{feature_name}"

    if output_dir.exists() and any(output_dir.glob("*_summary.csv")):
        raise FileExistsError(f"Results already exist: {output_dir}")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    baseline = pd.read_csv(
        results_dir / "baseline_predictions.csv",
        parse_dates=["decision_time", "target_time"],
    )

    total = (
        len(periods)
        * len(horizons)
        * len(models)
        * len(blocks)
        * len(window_types)
    )

    completed = 0
    start_time = perf_counter()

    print(f"\n===== {experiment_id}: {feature_name} =====")
    print("Periods:", periods)
    print("Windows:", window_types)
    print("Monthly blocks:", len(blocks))
    print("Planned fits:", total)

    for period in periods:

        feature = f"{feature_name}_{period}"

        print(f"\n===== FEATURE: {feature} =====")

        data = prepare_data(
            config,
            return_period=period,
            feature_name=feature_name,
            warmup_bars=experiment["warmup_bars"],
        )

        metric_rows = []
        prediction_tables = []

        for horizon in horizons:

            frame = horizon_frame(data, horizon)

            for block_id, (test_start, test_end) in enumerate(
                blocks, start=1
            ):

                for window_type in window_types:

                    train, test, info = walk_forward_split(
                        frame=frame,
                        test_start=test_start,
                        test_end=test_end,
                        window_type=window_type,
                        start_date=settings["start_date"],
                        rolling_months=settings["rolling_months"],
                    )

                    # Verify alignment with the baseline.
                    reference = baseline[
                        (baseline["horizon_days"] == horizon)
                        & (baseline["block_id"] == block_id)
                        & (baseline["window_type"] == window_type)
                    ]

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

                    X_train = train[[feature]]
                    y_train = train["y"]
                    X_test = test[[feature]]

                    for model_name in models:

                        fit_start = perf_counter()

                        pipeline = make_pipeline(
                            model_name,
                            random_state=config["project"]["random_state"],
                        )

                        pipeline.set_params(
                            prep=make_preprocessor(
                                [feature],
                                [],
                            )
                        )

                        pipeline.fit(X_train, y_train)

                        training_seconds = (
                            perf_counter() - fit_start
                        )

                        predicted = pipeline.predict(X_test)

                        if hasattr(pipeline, "decision_function"):

                            scores = pipeline.decision_function(
                                X_test
                            )

                            score_type = "decision_function"

                        else:

                            scores = pipeline.predict_proba(
                                X_test
                            )[:, 1]

                            score_type = "probability"

                        predictions = prediction_frame(
                            frame=test,
                            predicted=predicted,
                            scores=scores,
                            model=model_name,
                            horizon=horizon,
                            score_type=score_type,
                        )

                        predictions["experiment"] = experiment_id
                        predictions["feature"] = feature
                        predictions["period"] = period
                        predictions["block_id"] = block_id
                        predictions["window_type"] = window_type
                        predictions["test_start"] = test_start
                        predictions["test_end"] = test_end

                        metrics = evaluate_predictions(
                            predictions
                        )

                        metric_rows.append({
                            "experiment": experiment_id,
                            "feature": feature,
                            "period": period,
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
                            f"{feature} | "
                            f"{model_name} | "
                            f"{horizon}d | "
                            f"Block={block_id} | "
                            f"{window_type} | "
                            f"BA={metrics['balanced_accuracy']:.4f} | "
                            f"ETA={remaining / 60:.1f}m"
                        )

        metrics_df = pd.DataFrame(metric_rows)

        predictions_df = pd.concat(
            prediction_tables,
            ignore_index=True,
        )

        expected_fits = (
            len(horizons)
            * len(models)
            * len(blocks)
            * len(window_types)
        )

        if len(metrics_df) != expected_fits:
            raise RuntimeError(
                f"Incomplete evaluations for {feature}."
            )

        if predictions_df.duplicated(
            subset=[
                "feature",
                "model",
                "horizon_days",
                "window_type",
                "decision_time",
            ]
        ).any():
            raise RuntimeError(
                f"Duplicate predictions for {feature}."
            )

        summary_rows = []

        for (model, horizon, window), group in (
            predictions_df.groupby(
                ["model", "horizon_days", "window_type"]
            )
        ):

            summary_rows.append({
                "experiment": experiment_id,
                "feature": feature,
                "period": period,
                "model": model,
                "horizon_days": horizon,
                "window_type": window,
                **evaluate_predictions(group),
                "prediction_up_rate": group["y_pred"].mean(),
            })

        summary_df = pd.DataFrame(summary_rows)

        metrics_df.to_csv(
            output_dir / f"{feature}_metrics.csv",
            index=False,
        )

        predictions_df.to_csv(
            output_dir / f"{feature}_predictions.csv",
            index=False,
        )

        summary_df.to_csv(
            output_dir / f"{feature}_summary.csv",
            index=False,
        )

        print(f"\nCompleted feature: {feature}")
        print("Saved evaluations:", len(metrics_df))

    if completed != total:
        raise RuntimeError("Incomplete experiment.")

    elapsed = perf_counter() - start_time

    print(f"\n===== {experiment_id} COMPLETED =====")
    print("Completed fits:", completed)
    print(f"Total runtime: {elapsed / 60:.2f} minutes")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one feature experiment.")
    parser.add_argument("--experiment", required=True, choices=load_config()["feature_experiments"])
    args = parser.parse_args()
    run_feature_experiment(args.experiment)
