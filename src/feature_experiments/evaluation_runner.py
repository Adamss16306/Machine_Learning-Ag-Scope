"""Evaluate selected model configurations on a later period."""

import argparse
import json
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd

from src.models import make_pipeline
from src.preprocessing import make_preprocessor

from src.feature_experiments.runner import load_config

from src.feature_experiments.feature_set_runner import (
    load_feature_sets,
)

from src.feature_experiments.validation_runner import (
    FEATURE_SETS,
    WINDOW_TYPES,
)

from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_split,
)

from src.evaluation import (
    baseline_predictions,
    evaluate_predictions,
    prediction_frame,
)

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from src.feature_experiments.runner import (
    ROOT,
    prepare_data,
)

from src.feature_experiments.feature_set_runner import (
    prepare_feature_set,
)

from src.feature_experiments.schedule import (
    build_schedule,
)

from src.part_b.data_splitter import (
    walk_forward_blocks,
)

from src.visualization import (
    save_evaluation_plots,
)


REQUIRED_COLUMNS = [
    "candidate_id",
    "feature_set",
    "model",
    "horizon_days",
    "window_type",
    "best_params",
    "best_cv_ba",
    "best_cv_auc",
    "n_cv_folds",
]


def evaluation_config(window_type):

    if window_type not in WINDOW_TYPES:
        raise ValueError("Invalid window type.")

    config = deepcopy(load_config())

    # Keep evaluation separate from validation.
    config["active_phase"] = "further_evaluation"

    config["splitting"]["window_types"] = [window_type]

    # Hyperparameters have already been selected.
    config["training"]["hyperparameter_tuning"] = False

    config["results"]["path"] = (
        "results/summary/feature_experiments/"
        f"further_evaluation/{window_type}"
    )

    return config


def parse_parameters(value):

    try:
        params = json.loads(value)

    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "best_params must contain valid JSON."
        ) from exc

    if not isinstance(params, dict):
        raise ValueError(
            "best_params must contain a JSON object."
        )

    # Only model parameters may be changed.
    for name, parameter in params.items():

        if not name.startswith("model__"):
            raise ValueError(
                f"Invalid model parameter: {name}"
            )

        if isinstance(parameter, float):
            if not np.isfinite(parameter):
                raise ValueError(
                    f"Non-finite parameter: {name}"
                )

    return params


def make_selected_pipeline(candidate, config):

    sets = load_feature_sets()

    features = sets[
        candidate["feature_set"]
    ]["features"]

    pipeline = make_pipeline(
        candidate["model"],
        random_state=config["project"]["random_state"],
    )

    # Use the selected feature set for preprocessing.
    pipeline.set_params(
        prep=make_preprocessor(features, [])
    )

    params = parse_parameters(
        candidate["best_params"]
    )

    if "model__random_state" in params:
        if params["model__random_state"] != (
            config["project"]["random_state"]
        ):
            raise ValueError(
                "Selected parameters change the random seed."
            )

    pipeline.set_params(**params)

    return pipeline, features


def load_selected_configurations(path):

    config = load_config()

    data = pd.read_csv(
        path,
        dtype={"candidate_id": str},
    )

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values in selected configurations."
        )

    data = data[REQUIRED_COLUMNS].copy()

    data["candidate_id"] = (
        data["candidate_id"].str.strip()
    )

    if data["candidate_id"].eq("").any():
        raise ValueError("Empty candidate ID.")

    if data["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate IDs.")

    if not data["feature_set"].isin(FEATURE_SETS).all():
        raise ValueError("Unknown feature set.")

    if not data["window_type"].isin(WINDOW_TYPES).all():
        raise ValueError("Unknown window type.")

    if not data["model"].isin(config["models"]).all():
        raise ValueError("Unknown model.")

    data["horizon_days"] = pd.to_numeric(
        data["horizon_days"],
        errors="raise",
    )

    if not data["horizon_days"].isin(
        config["targets"]["horizons"]
    ).all():
        raise ValueError("Unknown prediction horizon.")

    data["horizon_days"] = (
        data["horizon_days"].astype(int)
    )

    # Keep exactly one configuration per model and horizon.
    keys = ["model", "horizon_days"]

    if data.duplicated(keys).any():
        raise ValueError(
            "Duplicate model-horizon configurations."
        )

    expected = set(
        product(
            config["models"],
            config["targets"]["horizons"],
        )
    )

    actual = set(
        data[keys].itertuples(
            index=False,
            name=None,
        )
    )

    if actual != expected:
        raise ValueError(
            "Incomplete model-horizon configurations."
        )

    for column in ["best_cv_ba", "best_cv_auc"]:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

        if not data[column].between(0, 1).all():
            raise ValueError(
                f"Invalid metric: {column}"
            )

    folds = pd.to_numeric(
        data["n_cv_folds"],
        errors="raise",
    )

    if (
        not np.isfinite(folds).all()
        or (folds < 2).any()
        or (folds % 1 != 0).any()
    ):
        raise ValueError("Invalid CV fold count.")

    data["n_cv_folds"] = folds.astype(int)

    # Check all parameters before any model training.
    for candidate in data.to_dict("records"):
        make_selected_pipeline(candidate, config)

    return data

def evaluate_candidate(
    candidate,
    config,
    data,
    schedule,
    calendar,
):
    """Evaluate one fixed configuration across monthly blocks."""

    horizon = int(candidate["horizon_days"])
    window_type = candidate["window_type"]
    model_name = candidate["model"]

    frame = horizon_frame(data, horizon)

    metric_rows = []
    prediction_tables = []
    baseline_tables = []

    settings = config["splitting"]

    for block_id, test_start, test_end in schedule[horizon]:

        train, test, info = walk_forward_split(
            frame=frame,
            test_start=test_start,
            test_end=test_end,
            window_type=window_type,
            start_date=settings["start_date"],
            rolling_months=settings["rolling_months"],
        )

        # Training outcomes must be known before testing.
        if not train["target_time"].lt(test_start).all():
            raise RuntimeError(
                "Training labels overlap the test period."
            )

        columns = [
            "decision_time",
            "target_time",
            "y_true",
        ]

        reference = calendar.loc[
            (calendar["horizon_days"] == horizon)
            & (calendar["decision_time"] >= test_start)
            & (calendar["decision_time"] < test_end),
            columns,
        ].reset_index(drop=True)

        actual = test[
            ["decision_time", "target_time", "y"]
        ].rename(
            columns={"y": "y_true"}
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            reference,
            actual,
            check_dtype=False,
        )

        # Start with a fresh pipeline for every block.
        pipeline, features = make_selected_pipeline(
            candidate,
            config,
        )

        pipeline.fit(
            train[features],
            train["y"],
        )

        if not np.array_equal(
            pipeline.classes_, [0, 1]
        ):
            raise RuntimeError(
                "Expected both binary classes."
            )

        predicted = pipeline.predict(test[features])

        if hasattr(pipeline, "decision_function"):

            scores = pipeline.decision_function(
                test[features]
            )

            score_type = "decision_function"

        else:

            scores = pipeline.predict_proba(
                test[features]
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

        metadata = {
            "candidate_id": candidate["candidate_id"],
            "feature_set": candidate["feature_set"],
            "window_type": window_type,
            "block_id": block_id,
            "test_start": test_start,
            "test_end": test_end,
        }

        predictions = predictions.assign(**metadata)

        metrics = evaluate_predictions(predictions)

        metric_rows.append({
            **metadata,
            "model": model_name,
            "horizon_days": horizon,
            **info,
            **metrics,
            "prediction_up_rate": predicted.mean(),
        })

        prediction_tables.append(predictions)

        # Baselines use training labels and historical prices.
        history = data.loc[
            data["decision_time"] < test_end
        ]

        baselines = baseline_predictions(
            train=train,
            test=test,
            history=history,
            horizon=horizon,
        )

        baselines = baselines.assign(**metadata)

        baseline_tables.append(baselines)

        print(
            f"{candidate['candidate_id']} | "
            f"{model_name} | {horizon}d | "
            f"{window_type} | Block={block_id} | "
            f"BA={metrics['balanced_accuracy']:.4f}"
        )

    if not prediction_tables:
        raise RuntimeError(
            "No evaluated predictions for this candidate."
        )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(
            prediction_tables,
            ignore_index=True,
        ),
        pd.concat(
            baseline_tables,
            ignore_index=True,
        ),
    )
def deduplicate_baselines(predictions):

    result = predictions.drop(
        columns=["candidate_id", "feature_set"],
        errors="ignore",
    ).drop_duplicates()

    keys = [
        "model",
        "window_type",
        "horizon_days",
        "decision_time",
    ]

    # Repeated baseline observations must be identical.
    if result.duplicated(keys).any():
        raise ValueError(
            "Conflicting baseline predictions."
        )

    return result.reset_index(drop=True)

def summarize_evaluation(predictions, keys):

    rows = []

    for key, group in predictions.groupby(
        keys,
        sort=True,
    ):

        if not isinstance(key, tuple):
            key = (key,)

        rows.append({
            **dict(zip(keys, key)),
            **evaluate_predictions(group),
            "prediction_up_rate": group["y_pred"].mean(),
        })

    return pd.DataFrame(rows)

def export_evaluation(
    selected,
    metrics,
    predictions,
    baselines,
    calendar,
    manifest,
    output_dir,
):

    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}"
        )

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_keys = [
        "candidate_id",
        "feature_set",
        "model",
        "window_type",
        "horizon_days",
    ]

    baseline_keys = [
        "model",
        "window_type",
        "horizon_days",
    ]

    pooled = summarize_evaluation(
        predictions,
        model_keys,
    )

    yearly = summarize_evaluation(
        predictions.assign(
            year=predictions["decision_time"].dt.year
        ),
        model_keys + ["year"],
    )

    baseline_summary = summarize_evaluation(
        baselines,
        baseline_keys,
    )

    baseline_monthly = summarize_evaluation(
        baselines,
        baseline_keys + ["block_id"],
    )

    # Compare every model with its matching baselines.
    reference = baseline_summary.rename(
        columns={
            "model": "baseline",
            "balanced_accuracy": "baseline_ba",
            "accuracy": "baseline_accuracy",
            "roc_auc": "baseline_auc",
            "n_rows": "baseline_n_rows",
        }
    )

    reference = reference[
        [
            "baseline",
            "window_type",
            "horizon_days",
            "baseline_ba",
            "baseline_accuracy",
            "baseline_auc",
            "baseline_n_rows",
        ]
    ]

    comparison = pooled.merge(
        reference,
        on=["window_type", "horizon_days"],
        how="left",
        validate="many_to_many",
    )

    if comparison["baseline"].isna().any():
        raise ValueError("Missing matching baseline.")

    if not comparison["n_rows"].eq(
        comparison["baseline_n_rows"]
    ).all():
        raise ValueError(
            "Model and baseline row counts differ."
        )

    if not comparison.groupby("candidate_id").size().eq(3).all():
        raise ValueError(
            "Expected three baselines per candidate."
        )

    comparison["ba_gain_pp"] = 100 * (
        comparison["balanced_accuracy"]
        - comparison["baseline_ba"]
    )

    # Keep window-specific baselines separate in plots.
    plot_baselines = baselines.copy()

    plot_baselines["model"] = (
        plot_baselines["model"]
        + " ("
        + plot_baselines["window_type"]
        + ")"
    )

    plot_data = pd.concat(
        [predictions, plot_baselines],
        ignore_index=True,
    )

    # Publish results only after all exports succeed.
    with TemporaryDirectory(
        dir=output_dir.parent
    ) as temp:

        staging = Path(temp) / "results"
        staging.mkdir()

        tables = {
            "selected_configurations": selected,
            "monthly_metrics": metrics,
            "pooled_summary": pooled,
            "yearly_metrics": yearly,
            "predictions": predictions,
            "baseline_predictions": baselines,
            "baseline_summary": baseline_summary,
            "baseline_monthly_metrics": baseline_monthly,
            "baseline_comparison": comparison,
            "split_calendar": calendar,
        }

        for name, table in tables.items():

            table.to_csv(
                staging / f"{name}.csv",
                index=False,
            )

        save_evaluation_plots(
            plot_data,
            staging / "plots",
        )

        with (staging / "manifest.json").open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(
                manifest,
                file,
                indent=2,
                default=str,
            )

        staging.rename(output_dir)

    return pooled

def run_further_evaluation(selection_path, output_dir=None):

    selection_path = Path(selection_path)

    if output_dir is None:
        output_dir = (
            ROOT
            / "results/summary/feature_experiments"
            / "further_evaluation/selected_run"
        )

    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Results already exist: {output_dir}"
        )

    # Validate the final selection before opening evaluation data.
    selected = load_selected_configurations(
        selection_path
    )

    config = evaluation_config("rolling")

    period = config["experiments"]["further_evaluation"]
    settings = config["splitting"]

    start = pd.Timestamp(
        period["start_date"],
        tz="UTC",
    )

    end = pd.Timestamp(
        period["end_date"],
        tz="UTC",
    )

    blocks = walk_forward_blocks(
        first_test_date=start,
        end_test_date=end,
        final_test_start=(
            end - pd.DateOffset(
                months=settings["test_months"]
            )
        ),
        test_months=settings["test_months"],
        step_months=settings["step_months"],
    )

    # Build the calendar independently of the selected features.
    base_data = prepare_data(config)

    schedule, skipped, calendar = build_schedule(
        config,
        base_data,
        blocks,
    )

    expected_fits = sum(
        len(schedule[int(horizon)])
        for horizon in selected["horizon_days"]
    )

    feature_cache = {}

    metric_tables = []
    prediction_tables = []
    baseline_tables = []

    for candidate in selected.to_dict("records"):

        name = candidate["feature_set"]

        candidate_config = evaluation_config(
            candidate["window_type"]
        )

        if name not in feature_cache:

            data = prepare_feature_set(
                candidate_config,
                load_feature_sets()[name]["features"],
            )

            # Feature preparation must preserve the same observations.
            _, feature_skipped, feature_calendar = build_schedule(
                candidate_config,
                data,
                blocks,
            )

            pd.testing.assert_frame_equal(
                calendar.reset_index(drop=True),
                feature_calendar.reset_index(drop=True),
                check_dtype=False,
            )

            if feature_skipped != skipped:
                raise ValueError(
                    "Feature calendar skips do not match."
                )

            feature_cache[name] = data

        metrics, predictions, baselines = evaluate_candidate(
            candidate=candidate,
            config=candidate_config,
            data=feature_cache[name],
            schedule=schedule,
            calendar=calendar,
        )

        metric_tables.append(metrics)
        prediction_tables.append(predictions)
        baseline_tables.append(baselines)

    metrics = pd.concat(
        metric_tables,
        ignore_index=True,
    )

    predictions = pd.concat(
        prediction_tables,
        ignore_index=True,
    )

    baselines = deduplicate_baselines(
        pd.concat(
            baseline_tables,
            ignore_index=True,
        )
    )

    if len(metrics) != expected_fits:
        raise RuntimeError(
            "Incomplete further evaluation fits."
        )

    if predictions.duplicated(
        ["candidate_id", "decision_time"]
    ).any():
        raise RuntimeError(
            "Duplicate model predictions."
        )

    manifest = {
        "phase": "further_evaluation",
        "evaluation_start": str(start),
        "evaluation_end": str(end),
        "selection_sha256": sha256(
            selection_path.read_bytes()
        ).hexdigest(),
        "configuration_count": len(selected),
        "planned_fits": expected_fits,
        "completed_fits": len(metrics),
        "prediction_count": len(predictions),
        "baseline_prediction_count": len(baselines),
        "skipped_blocks": skipped,
        "train_only_preprocessing": True,
        "hyperparameter_tuning": False,
        "config": config,
    }

    pooled = export_evaluation(
        selected,
        metrics,
        predictions,
        baselines,
        calendar,
        manifest,
        output_dir,
    )

    print("\n===== FURTHER EVALUATION RESULTS =====")

    print(
        pooled[
            [
                "model",
                "horizon_days",
                "window_type",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
            ]
        ].to_string(index=False)
    )

    print("\nCompleted fits:", len(metrics))
    print("Predictions:", len(predictions))
    print("Saved to:", output_dir)

    return pooled

def main():

    parser = argparse.ArgumentParser(
        description="Run further model evaluation."
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--check-input",
        help="Check selected configurations without training",
    )

    group.add_argument(
        "--run",
        help="Run evaluation using approved configurations",
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    if args.check_input:

        selected = load_selected_configurations(
            args.check_input
        )

        print("Selected configurations:", len(selected))

        print(
            selected.to_string(index=False)
        )

    else:

        run_further_evaluation(
            selection_path=args.run,
            output_dir=args.output,
        )


if __name__ == "__main__":
    main()