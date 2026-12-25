"""Tests for selected evaluation configurations."""

from itertools import product

import pandas as pd
import pytest

import numpy as np

from src.feature_experiments.feature_set_runner import (
    load_feature_sets,
)

from src.feature_experiments.schedule import (
    build_schedule,
)

from src.feature_experiments.evaluation_runner import (
    evaluate_candidate,
)

from src.feature_experiments.runner import load_config

from src.feature_experiments.evaluation_runner import (
    evaluation_config,
    parse_parameters,
    load_selected_configurations,
    make_selected_pipeline,
)

from src.feature_experiments.evaluation_runner import (
    deduplicate_baselines,
    summarize_evaluation,
)

from src.feature_experiments.evaluation_runner import (
    export_evaluation,
)


@pytest.fixture
def candidates():

    config = load_config()
    rows = []

    pairs = product(
        config["models"],
        config["targets"]["horizons"],
    )

    for number, (model, horizon) in enumerate(pairs, 1):

        rows.append({
            "candidate_id": f"C{number:02d}",
            "feature_set": "compact",
            "model": model,
            "horizon_days": horizon,
            "window_type": "rolling",
            "best_params": "{}",
            "best_cv_ba": 0.53,
            "best_cv_auc": 0.54,
            "n_cv_folds": 5,
        })

    return pd.DataFrame(rows)


def test_evaluation_config():

    original = load_config()

    config = evaluation_config("rolling")

    assert config["active_phase"] == "further_evaluation"

    assert config["splitting"]["window_types"] == [
        "rolling"
    ]

    assert not config["training"]["hyperparameter_tuning"]

    assert config["splitting"]["start_date"] == "2015-01-01"

    period = config["experiments"]["further_evaluation"]

    assert period["start_date"] == "2024-01-01"
    assert period["end_date"] == "2026-12-01"

    assert load_config() == original


def test_valid_parameters():

    params = parse_parameters(
        '{"model__C": 10, "model__gamma": "scale"}'
    )

    assert params["model__C"] == 10
    assert params["model__gamma"] == "scale"


@pytest.mark.parametrize(
    "value",
    [
        "invalid",
        "[]",
        '{"prep": null}',
        '{"model__C": NaN}',
    ],
)
def test_invalid_parameters(value):

    with pytest.raises(ValueError):
        parse_parameters(value)


def test_complete_configurations(candidates, tmp_path):

    path = tmp_path / "selected.csv"
    candidates.to_csv(path, index=False)

    result = load_selected_configurations(path)

    assert len(result) == 15


def test_missing_configuration(candidates, tmp_path):

    path = tmp_path / "selected.csv"
    candidates.iloc[:-1].to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_selected_configurations(path)


def test_duplicate_configuration(candidates, tmp_path):

    path = tmp_path / "selected.csv"

    candidates.loc[1, "horizon_days"] = (
        candidates.loc[0, "horizon_days"]
    )

    candidates.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_selected_configurations(path)


def test_invalid_feature_set(candidates, tmp_path):

    path = tmp_path / "selected.csv"

    candidates.loc[0, "feature_set"] = "unknown"

    candidates.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_selected_configurations(path)


def test_selected_pipeline():

    candidate = {
        "feature_set": "compact_plus_return133",
        "model": "svm",
        "best_params": '{"model__C": 10}',
    }

    pipeline, features = make_selected_pipeline(
        candidate,
        load_config(),
    )

    assert len(features) == 7

    assert pipeline.get_params()["model__C"] == 10


def test_unknown_model_parameter():

    candidate = {
        "feature_set": "compact",
        "model": "svm",
        "best_params": '{"model__unknown": 1}',
    }

    with pytest.raises(ValueError):
        make_selected_pipeline(
            candidate,
            load_config(),

        )




def test_final_empty_evaluation_block():

    config = evaluation_config("rolling")

    config["targets"]["horizons"] = [30]

    data = pd.DataFrame({
        "decision_time": [
            pd.Timestamp(
                "2026-10-01", tz="UTC"
            ),
        ],
        "target_time_30": [
            pd.Timestamp(
                "2026-10-31", tz="UTC"
            ),
        ],
        "label_30": [1],
    })

    blocks = [
        (
            pd.Timestamp(
                "2026-10-01", tz="UTC"
            ),
            pd.Timestamp(
                "2026-11-01", tz="UTC"
            ),
        ),
        (
            pd.Timestamp(
                "2026-11-01", tz="UTC"
            ),
            pd.Timestamp(
                "2026-12-01", tz="UTC"
            ),
        ),
    ]

    schedule, skipped, calendar = build_schedule(
        config, data, blocks
    )

    assert len(schedule[30]) == 1
    assert len(skipped) == 1
    assert skipped[0]["block_id"] == 2
    assert len(calendar) == 1


def test_candidate_walk_forward_evaluation():

    config = evaluation_config("rolling")

    config["targets"]["horizons"] = [1]

    # Use a short synthetic evaluation period.
    config["experiments"]["further_evaluation"] = {
        "start_date": "2024-01-01",
        "end_date": "2024-03-01",
    }

    dates = pd.date_range(
        "2023-01-01",
        "2024-02-28",
        freq="D",
        tz="UTC",
    )

    n_rows = len(dates)

    data = pd.DataFrame({
        "decision_time": dates,
        "target_time_1": (
            dates + pd.Timedelta(days=1)
        ),
        "label_1": np.arange(n_rows) % 2,
        "close": 20 + np.arange(n_rows) % 7,
    })

    features = load_feature_sets()[
        "compact"
    ]["features"]

    for number, feature in enumerate(features, 1):

        data[feature] = np.sin(
            np.arange(n_rows) / number
        )

    blocks = [
        (
            pd.Timestamp(
                "2024-01-01", tz="UTC"
            ),
            pd.Timestamp(
                "2024-02-01", tz="UTC"
            ),
        ),
        (
            pd.Timestamp(
                "2024-02-01", tz="UTC"
            ),
            pd.Timestamp(
                "2024-03-01", tz="UTC"
            ),
        ),
    ]

    schedule, skipped, calendar = build_schedule(
        config, data, blocks
    )

    candidate = {
        "candidate_id": "C01",
        "model": "naive_bayes",
        "feature_set": "compact",
        "horizon_days": 1,
        "window_type": "rolling",
        "best_params": "{}",
    }

    metrics, predictions, baselines = evaluate_candidate(
        candidate,
        config,
        data,
        schedule,
        calendar,
    )

    assert not skipped

    assert len(metrics) == 2
    assert len(predictions) == 59
    assert len(baselines) == 59 * 3

    assert predictions["candidate_id"].eq("C01").all()

    assert predictions["model"].eq(
        "naive_bayes"
    ).all()

    assert set(baselines["model"]) == {
        "always_up",
        "train_majority",
        "previous_period",
    }

    assert predictions["target_time"].lt(
        pd.Timestamp("2024-03-01", tz="UTC")
    ).all()

    assert not predictions.duplicated(
        ["decision_time"]
    ).any()



def test_duplicate_baselines_are_removed():

    row = {
        "model": "always_up",
        "window_type": "rolling",
        "horizon_days": 1,
        "decision_time": pd.Timestamp(
            "2024-01-01", tz="UTC"
        ),
        "target_time": pd.Timestamp(
            "2024-01-02", tz="UTC"
        ),
        "y_true": 1,
        "y_pred": 1,
        "score": 1.0,
    }

    data = pd.DataFrame([
        {
            **row,
            "candidate_id": "C01",
            "feature_set": "compact",
        },
        {
            **row,
            "candidate_id": "C02",
            "feature_set": "compact_plus_return133",
        },
    ])

    result = deduplicate_baselines(data)

    assert len(result) == 1


def test_conflicting_baselines_are_rejected():

    data = pd.DataFrame({
        "model": ["always_up", "always_up"],
        "window_type": ["rolling", "rolling"],
        "horizon_days": [1, 1],
        "decision_time": [
            pd.Timestamp(
                "2024-01-01", tz="UTC"
            )
        ] * 2,
        "y_true": [1, 1],
        "y_pred": [1, 0],
        "score": [1.0, 0.0],
    })

    with pytest.raises(ValueError):
        deduplicate_baselines(data)


def test_pooled_metrics():

    predictions = pd.DataFrame({
        "model": ["svm"] * 4,
        "horizon_days": [1] * 4,
        "y_true": [0, 0, 1, 1],
        "y_pred": [0, 1, 1, 1],
        "score": [0.1, 0.7, 0.8, 0.9],
    })

    result = summarize_evaluation(
        predictions,
        ["model", "horizon_days"],
    )

    assert len(result) == 1
    assert result.iloc[0]["n_rows"] == 4

    assert result.iloc[0]["accuracy"] == pytest.approx(
        0.75
    )

    assert result.iloc[0][
        "balanced_accuracy"
    ] == pytest.approx(0.75)




def test_full_evaluation_export(tmp_path):

    dates = pd.date_range(
        "2024-01-01",
        periods=4,
        freq="D",
        tz="UTC",
    )

    predictions = pd.DataFrame({
        "candidate_id": ["C01"] * 4,
        "feature_set": ["compact"] * 4,
        "model": ["svm"] * 4,
        "window_type": ["rolling"] * 4,
        "horizon_days": [1] * 4,
        "decision_time": dates,
        "target_time": dates + pd.Timedelta(days=1),
        "y_true": [0, 0, 1, 1],
        "y_pred": [0, 1, 1, 1],
        "score": [0.1, 0.7, 0.8, 0.9],
        "block_id": [1] * 4,
    })

    baselines = pd.concat(
        [
            predictions.assign(
                model=name,
                y_pred=1,
                score=1.0,
            )
            for name in (
                "always_up",
                "train_majority",
                "previous_period",
            )
        ],
        ignore_index=True,
    )

    baselines = deduplicate_baselines(baselines)

    selected = pd.DataFrame({
        "candidate_id": ["C01"],
        "feature_set": ["compact"],
        "model": ["svm"],
        "horizon_days": [1],
        "window_type": ["rolling"],
        "best_params": ["{}"],
    })

    metrics = pd.DataFrame({
        "candidate_id": ["C01"],
        "accuracy": [0.75],
    })

    calendar = predictions[
        [
            "decision_time",
            "target_time",
            "horizon_days",
            "y_true",
        ]
    ].copy()

    output = tmp_path / "evaluation"

    pooled = export_evaluation(
        selected=selected,
        metrics=metrics,
        predictions=predictions,
        baselines=baselines,
        calendar=calendar,
        manifest={"phase": "synthetic_test"},
        output_dir=output,
    )

    assert pooled.iloc[0]["accuracy"] == pytest.approx(
        0.75
    )

    required_files = [
        "selected_configurations.csv",
        "monthly_metrics.csv",
        "pooled_summary.csv",
        "yearly_metrics.csv",
        "predictions.csv",
        "baseline_predictions.csv",
        "baseline_summary.csv",
        "baseline_monthly_metrics.csv",
        "baseline_comparison.csv",
        "split_calendar.csv",
        "manifest.json",
    ]

    for filename in required_files:
        assert (output / filename).is_file()

    assert len(list(
        (output / "plots").glob("*.png")
    )) == 2

    comparison = pd.read_csv(
        output / "baseline_comparison.csv"
    )

    assert len(comparison) == 3
    assert comparison["ba_gain_pp"].eq(25).all()

    # Existing results must never be overwritten.
    with pytest.raises(FileExistsError):

        export_evaluation(
            selected,
            metrics,
            predictions,
            baselines,
            calendar,
            {},
            output,
        )