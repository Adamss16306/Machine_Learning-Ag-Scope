
"""Tests for the generic hyperparameter tuning runner."""

import json

import numpy as np
import pandas as pd
import pytest

from src.models import MODEL_NAMES

from src.feature_experiments.tuning_runner import (
    CUTOFF,
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    DEFAULT_CANDIDATES,
    load_candidates,
    parameter_options,
    make_tuning_pipeline,
    evaluate_option,
    rank_options,
    prepare_folds,
    json_text,
    json_safe,
    atomic_json,
    run_option,
    run_tuning,
)

from src.feature_experiments.validation_runner import (
    validation_config,
)

from src.part_b.data_splitter import (
    walk_forward_split,
)


@pytest.fixture
def candidate():
    return {
        "candidate_id": "test_candidate",
        "feature_set": "compact",
        "model": "naive_bayes",
        "horizon_days": 1,
        "window_type": "rolling",
        "validation_ba": 0.52,
        "validation_auc": 0.53,
    }


@pytest.fixture
def candidates_csv(tmp_path, candidate):
    path = tmp_path / "candidates.csv"

    second = {
        **candidate,
        "candidate_id": "rf_candidate",
        "model": "random_forest",
    }

    pd.DataFrame(
        [candidate, second]
    ).to_csv(path, index=False)

    return path


@pytest.fixture
def chronological_frame():
    dates = pd.date_range(
        "2019-01-01",
        "2021-03-01",
        freq="D",
        tz="UTC",
    )

    return pd.DataFrame({
        "decision_time": dates,
        "target_time": dates + pd.Timedelta(days=7),
        "y": np.arange(len(dates)) % 2,
        "feature_a": np.arange(len(dates), dtype=float),
    })


@pytest.fixture
def synthetic_folds():
    folds = []

    for block_id, month in enumerate([1, 2], start=1):
        start = pd.Timestamp(
            year=2021,
            month=month,
            day=1,
            tz="UTC",
        )

        train_dates = pd.date_range(
            start - pd.Timedelta(days=20),
            periods=12,
            freq="D",
        )

        test_dates = pd.date_range(
            start,
            periods=4,
            freq="D",
        )

        train = pd.DataFrame({
            "decision_time": train_dates,
            "target_time": (
                train_dates + pd.Timedelta(days=1)
            ),
            "y": [0, 1] * 6,
            "feature_a": np.arange(12, dtype=float),
        })

        test = pd.DataFrame({
            "decision_time": test_dates,
            "target_time": (
                test_dates + pd.Timedelta(days=1)
            ),
            "y": [0] * 4 if block_id == 1 else [1] * 4,
            "feature_a": [100, 101, 102, 103],
        })

        folds.append({
            "block_id": block_id,
            "train": train,
            "test": test,
            "info": {},
        })

    return folds


def test_load_agreed_schema(candidates_csv):
    result = load_candidates(candidates_csv)

    assert len(result) == 2
    assert list(result.columns) == INPUT_COLUMNS


def test_filter_by_model(candidates_csv):
    result = load_candidates(
        candidates_csv,
        models=["random_forest"],
    )

    assert len(result) == 1
    assert result.iloc[0]["model"] == "random_forest"


def test_legacy_candidate_schema(tmp_path, candidate):
    path = tmp_path / "legacy.csv"

    frame = pd.DataFrame([candidate])

    frame = frame.drop(columns="candidate_id")

    frame = frame.rename(columns={
        "validation_ba": "balanced_accuracy",
        "validation_auc": "roc_auc",
    })

    frame.to_csv(path, index=False)

    result = load_candidates(path)

    assert list(result.columns) == INPUT_COLUMNS

    assert result.iloc[0]["candidate_id"] == (
        "naive_bayes__1d__rolling__compact"
    )

    assert result.iloc[0]["validation_ba"] == 0.52
    assert result.iloc[0]["validation_auc"] == 0.53


def test_duplicate_configuration(tmp_path, candidate):
    path = tmp_path / "duplicates.csv"

    second = {
        **candidate,
        "candidate_id": "different_id",
    }

    pd.DataFrame(
        [candidate, second]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate"):
        load_candidates(path)


def test_duplicate_candidate_id(tmp_path, candidate):
    path = tmp_path / "duplicate_ids.csv"

    second = {
        **candidate,
        "window_type": "expanding",
    }

    pd.DataFrame(
        [candidate, second]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_candidates(path)


@pytest.mark.parametrize(
    "column,value",
    [
        ("model", "unknown_model"),
        ("window_type", "random"),
        ("horizon_days", 15),
        ("feature_set", "unknown_set"),
        ("validation_ba", 1.5),
        ("validation_auc", -0.1),
    ],
)
def test_invalid_candidate(
    tmp_path,
    candidate,
    column,
    value,
):
    path = tmp_path / "invalid.csv"

    pd.DataFrame([
        {**candidate, column: value}
    ]).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_candidates(path)


def test_empty_model_filter(candidates_csv):
    with pytest.raises(
        ValueError,
        match="No matching candidates",
    ):
        load_candidates(
            candidates_csv,
            models=["svm"],
        )


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_all_models_and_parameter_grids(model):
    options = parameter_options(model)

    assert options[0]["is_default"] is True
    assert options[0]["params"] == {}
    assert len(options) > 1

    for option in options:
        pipeline = make_tuning_pipeline(
            model,
            ["feature_a"],
        )

        params = json.loads(
            json_text(option["params"])
        )

        pipeline.set_params(**params)


@pytest.mark.parametrize(
    "window_type",
    ["rolling", "expanding"],
)
def test_chronological_purged_split(
    chronological_frame,
    window_type,
):
    boundary = pd.Timestamp(
        "2021-01-01",
        tz="UTC",
    )

    train, test, info = walk_forward_split(
        frame=chronological_frame,
        test_start=boundary,
        test_end="2021-02-01",
        window_type=window_type,
        start_date="2019-01-01",
        rolling_months=12,
    )

    assert train["decision_time"].lt(boundary).all()
    assert train["target_time"].lt(boundary).all()
    assert test["decision_time"].ge(boundary).all()

    assert not (
        train["target_time"] == boundary
    ).any()

    assert info["purged_rows"] > 0

    expected_start = (
        "2020-01-01"
        if window_type == "rolling"
        else "2019-01-01"
    )

    assert train["decision_time"].min() == (
        pd.Timestamp(expected_start, tz="UTC")
    )


def test_preprocessing_is_fitted_on_train_only(
    synthetic_folds,
):
    fold = synthetic_folds[0]

    train = fold["train"]
    test = fold["test"]

    pipeline = make_tuning_pipeline(
        "naive_bayes",
        ["feature_a"],
    )

    pipeline.fit(
        train[["feature_a"]],
        train["y"],
    )

    scaler = (
        pipeline.named_steps["prep"]
        .named_transformers_["numeric"]
        .named_steps["scale"]
    )

    expected = train["feature_a"].mean()

    combined = pd.concat([
        train["feature_a"],
        test["feature_a"],
    ]).mean()

    assert scaler.mean_[0] == pytest.approx(expected)
    assert scaler.mean_[0] != pytest.approx(combined)

    pipeline.predict(test[["feature_a"]])

    assert scaler.mean_[0] == pytest.approx(expected)


def test_single_class_folds(
    candidate,
    synthetic_folds,
):
    result = evaluate_option(
        candidate,
        ["feature_a"],
        synthetic_folds,
        parameter_options("naive_bayes")[0],
    )

    assert result["n_cv_folds"] == 2
    assert result["undefined_ba_folds"] == 2
    assert result["undefined_auc_folds"] == 2

    for fold in result["fold_metrics"]:
        assert np.isnan(fold["balanced_accuracy"])
        assert np.isnan(fold["roc_auc"])

    # Both classes exist across the pooled predictions.
    assert np.isfinite(result["balanced_accuracy"])
    assert np.isfinite(result["roc_auc"])
    assert result["n_rows"] == 8


def test_fully_single_class_pooled_result(
    candidate,
    synthetic_folds,
):
    result = evaluate_option(
        candidate,
        ["feature_a"],
        synthetic_folds[:1],
        parameter_options("naive_bayes")[0],
    )

    assert np.isnan(result["balanced_accuracy"])
    assert np.isnan(result["roc_auc"])

    with pytest.raises(
        ValueError,
        match="No defined pooled BA",
    ):
        rank_options([result])


def test_balanced_accuracy_has_priority():
    results = [
        {
            "parameter_id": 0,
            "balanced_accuracy": 0.51,
            "roc_auc": 0.90,
        },
        {
            "parameter_id": 1,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.50,
        },
    ]

    ranked = rank_options(results)

    assert ranked.iloc[0]["parameter_id"] == 1


def test_auc_breaks_ba_tie():
    results = [
        {
            "parameter_id": 0,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.51,
        },
        {
            "parameter_id": 1,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.54,
        },
    ]

    ranked = rank_options(results)

    assert ranked.iloc[0]["parameter_id"] == 1


def test_default_wins_exact_tie():
    results = [
        {
            "parameter_id": 1,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.54,
        },
        {
            "parameter_id": 0,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.54,
        },
    ]

    ranked = rank_options(results)

    assert ranked.iloc[0]["parameter_id"] == 0


def test_undefined_auc_is_ranked_last():
    results = [
        {
            "parameter_id": 0,
            "balanced_accuracy": 0.52,
            "roc_auc": np.nan,
        },
        {
            "parameter_id": 1,
            "balanced_accuracy": 0.52,
            "roc_auc": 0.51,
        },
    ]

    ranked = rank_options(results)

    assert ranked.iloc[0]["parameter_id"] == 1


def test_valid_parameter_json():
    params = {
        "model__max_depth": None,
        "model__min_samples_leaf": 5,
        "model__class_weight": "balanced",
    }

    decoded = json.loads(json_text(params))

    assert decoded == params

    pipeline = make_tuning_pipeline(
        "decision_tree",
        ["feature_a"],
    )

    pipeline.set_params(**decoded)

    assert pipeline.get_params()["model__max_depth"] is None


def test_undefined_metrics_json(tmp_path):
    path = tmp_path / "checkpoint.json"

    payload = {
        "balanced_accuracy": np.nan,
        "roc_auc": np.nan,
        "count": np.int64(3),
    }

    atomic_json(path, payload)

    restored = json.loads(path.read_text())

    assert restored["balanced_accuracy"] is None
    assert restored["roc_auc"] is None
    assert restored["count"] == 3

    assert json_safe(np.nan) is None


def test_checkpoint_resume(
    tmp_path,
    monkeypatch,
    candidate,
    synthetic_folds,
):
    option = parameter_options("naive_bayes")[0]

    arguments = (
        candidate,
        ["feature_a"],
        synthetic_folds,
        option,
        42,
        tmp_path,
        "test_signature",
    )

    original = run_option(
        *arguments,
        resume=False,
    )

    def unexpected_training(*args, **kwargs):
        pytest.fail("Resume must not refit a completed option.")

    monkeypatch.setattr(
        "src.feature_experiments.tuning_runner.evaluate_option",
        unexpected_training,
    )

    restored = run_option(
        *arguments,
        resume=True,
    )

    assert restored["params"] == original["params"]

    assert restored["balanced_accuracy"] == (
        original["balanced_accuracy"]
    )

    assert restored["roc_auc"] == original["roc_auc"]


def test_checkpoint_mismatch(
    tmp_path,
    candidate,
    synthetic_folds,
):
    option = parameter_options("naive_bayes")[0]

    arguments = (
        candidate,
        ["feature_a"],
        synthetic_folds,
        option,
        42,
        tmp_path,
        "expected_signature",
    )

    run_option(
        *arguments,
        resume=False,
    )

    path = tmp_path / "expected_signature_0.json"

    payload = json.loads(path.read_text())

    payload["signature"] = "wrong_signature"

    atomic_json(path, payload)

    with pytest.raises(
        ValueError,
        match="Checkpoint mismatch",
    ):
        run_option(
            *arguments,
            resume=True,
        )


def test_development_cutoff(candidate):
    config = validation_config("rolling")

    config["experiments"]["validation"]["end_date"] = (
        "2025-01-01"
    )

    with pytest.raises(
        ValueError,
        match="Unexpected development cutoff",
    ):
        prepare_folds(
            candidate,
            config,
            pd.DataFrame(),
        )


def test_expected_cutoff():
    assert CUTOFF == pd.Timestamp(
        "2024-01-01",
        tz="UTC",
    )


def test_output_schema():
    assert OUTPUT_COLUMNS == [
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


def test_dry_run_does_not_train(
    candidates_csv,
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "results"

    def unexpected_training(*args, **kwargs):
        pytest.fail("Dry run must not fit models.")

    monkeypatch.setattr(
        "src.feature_experiments.tuning_runner.evaluate_option",
        unexpected_training,
    )

    run_tuning(
        candidates_path=candidates_csv,
        models=["random_forest"],
        output_dir=output,
        dry_run=True,
    )

    assert not output.exists()


def test_team_candidate_file():
    if not DEFAULT_CANDIDATES.exists():
        pytest.skip("Team candidate CSV is not available.")

    candidates = load_candidates(DEFAULT_CANDIDATES)

    assert len(candidates) == 30

    assigned = load_candidates(
        DEFAULT_CANDIDATES,
        models=["random_forest", "xgboost"],
    )

    assert len(assigned) == 12

    assert assigned.groupby("model").size().to_dict() == {
        "random_forest": 6,
        "xgboost": 6,
    }

def test_end_to_end_tuning(
    tmp_path,
    monkeypatch,
    candidate,
    synthetic_folds,
):
    from src.feature_experiments import tuning_runner as runner

    path = tmp_path / "candidates.csv"
    output = tmp_path / "results"

    pd.DataFrame([candidate]).to_csv(
        path, index=False
    )

    monkeypatch.setattr(
        runner,
        "load_feature_sets",
        lambda: {
            "compact": {
                "features": ["feature_a"]
            }
        },
    )

    monkeypatch.setattr(
        runner,
        "prepare_feature_set",
        lambda *args: pd.DataFrame(),
    )

    monkeypatch.setattr(
        runner,
        "prepare_folds",
        lambda *args: (synthetic_folds, []),
    )

    monkeypatch.setattr(
        runner,
        "parameter_grid",
        lambda model: {
            "model__var_smoothing": [1e-7]
        },
    )

    runner.run_tuning(
        candidates_path=path,
        output_dir=output,
        n_jobs=1,
    )

    expected_files = [
        "best_parameters.csv",
        "tuning_results.csv",
        "default_reference.csv",
        "fold_definitions.csv",
        "fold_scores.csv",
        "manifest.json",
    ]

    for filename in expected_files:
        assert (output / filename).is_file()

    best = pd.read_csv(
        output / "best_parameters.csv"
    )

    assert list(best.columns) == OUTPUT_COLUMNS
    assert len(best) == 1
    assert best.iloc[0]["n_cv_folds"] == 2

    params = json.loads(
        best.iloc[0]["best_params"]
    )

    pipeline = make_tuning_pipeline(
        "naive_bayes",
        ["feature_a"],
    )

    pipeline.set_params(**params)

    details = pd.read_csv(
        output / "tuning_results.csv"
    )

    assert len(details) == 2

    defaults = pd.read_csv(
        output / "default_reference.csv"
    )

    assert len(defaults) == 1

    fold_scores = pd.read_csv(
        output / "fold_scores.csv"
    )

    assert len(fold_scores) == 4
    assert fold_scores["roc_auc"].isna().all()

    manifest = json.loads(
        (output / "manifest.json").read_text()
    )

    assert manifest["status"] == "completed"
    assert manifest["completed_candidates"] == 1
    assert manifest["completed_fits"] == 4

    def unexpected_training(*args, **kwargs):
        pytest.fail("Resume unexpectedly fitted a model.")

    monkeypatch.setattr(
        runner,
        "evaluate_option",
        unexpected_training,
    )

    runner.run_tuning(
        candidates_path=path,
        output_dir=output,
        n_jobs=1,
        resume=True,
    )

    restored = pd.read_csv(
        output / "best_parameters.csv"
    )

    pd.testing.assert_frame_equal(best, restored)
