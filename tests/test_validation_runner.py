"""Tests for the validation schedule and training boundaries."""

import pandas as pd
import pytest

from src.feature_experiments.runner import (
    load_config,
    prepare_data,
)

from src.feature_experiments.validation_runner import (
    FEATURE_SETS,
    validation_config,
)

from src.feature_experiments.feature_set_runner import (
    load_feature_sets,
)

from src.feature_experiments.schedule import (
    build_schedule,
)

from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_blocks,
    walk_forward_split,
)


@pytest.fixture(scope="module")
def validation_data():
    return prepare_data(validation_config("rolling"))


@pytest.fixture(scope="module")
def validation_blocks():

    return walk_forward_blocks(
        first_test_date="2021-01-01",
        end_test_date="2024-01-01",
        final_test_start="2023-12-01",
        test_months=1,
        step_months=1,
    )


def test_validation_config_isolated():

    original = load_config()

    rolling = validation_config("rolling")
    expanding = validation_config("expanding")

    assert rolling["active_phase"] == "validation"
    assert expanding["active_phase"] == "validation"

    assert rolling["splitting"]["window_types"] == ["rolling"]
    assert expanding["splitting"]["window_types"] == ["expanding"]

    assert rolling["results"]["path"] != expanding["results"]["path"]
    assert rolling["results"]["path"] != original["results"]["path"]

    assert rolling["splitting"]["start_date"] == "2015-01-01"
    assert not rolling["training"]["hyperparameter_tuning"]

    assert load_config() == original


def test_validation_feature_sets():

    sets = load_feature_sets()

    assert len(FEATURE_SETS) == 3

    assert len(sets["compact"]["features"]) == 6
    assert len(sets["compact_plus_return133"]["features"]) == 7

    backward = sets[
        "backward_without_volume_relative_31"
    ]["features"]

    assert len(backward) == 6

    forward = sets[
        "compact_plus_return133"
    ]["features"]

    assert set(forward) - set(backward) == {
        "volume_relative_31"
    }


def test_validation_schedule(
    validation_data,
    validation_blocks,
):

    schedule, skipped, calendar = build_schedule(
        validation_config("rolling"),
        validation_data,
        validation_blocks,
    )

    assert len(validation_blocks) == 36

    assert len(schedule[1]) == 36
    assert len(schedule[7]) == 36
    assert len(schedule[30]) == 35

    assert len(skipped) == 1
    assert skipped[0]["horizon_days"] == 30
    assert skipped[0]["block_id"] == 36

    assert sum(
        len(items) for items in schedule.values()
    ) == 107

    assert len(calendar) == 14215

    counts = calendar.groupby("horizon_days").size()

    assert counts.to_dict() == {
        1: 4786,
        7: 4767,
        30: 4662,
    }


def test_validation_calendar_boundaries(
    validation_data,
    validation_blocks,
):

    _, _, calendar = build_schedule(
        validation_config("rolling"),
        validation_data,
        validation_blocks,
    )

    start = pd.Timestamp("2021-01-01", tz="UTC")
    end = pd.Timestamp("2024-01-01", tz="UTC")

    assert calendar["decision_time"].ge(start).all()
    assert calendar["decision_time"].lt(end).all()
    assert calendar["target_time"].lt(end).all()

    requested = (
        calendar["decision_time"]
        + pd.to_timedelta(
            calendar["horizon_days"],
            unit="D",
        )
    )

    assert calendar["target_time"].ge(requested).all()

    assert not calendar.duplicated(
        ["horizon_days", "decision_time"]
    ).any()


@pytest.mark.parametrize(
    "window_type",
    ["rolling", "expanding"],
)
@pytest.mark.parametrize("horizon", [1, 7, 30])
def test_validation_training_purge(
    validation_data,
    window_type,
    horizon,
):

    frame = horizon_frame(validation_data, horizon)

    start = pd.Timestamp("2021-01-01", tz="UTC")
    end = pd.Timestamp("2021-02-01", tz="UTC")

    train, test, info = walk_forward_split(
        frame=frame,
        test_start=start,
        test_end=end,
        window_type=window_type,
        start_date="2015-01-01",
        rolling_months=12,
    )

    assert not train.empty
    assert not test.empty

    assert train["target_time"].max() < start
    assert test["decision_time"].ge(start).all()
    assert test["decision_time"].lt(end).all()

    assert train["decision_time"].max() < (
        test["decision_time"].min()
    )

    if window_type == "rolling":
        assert info["train_start"] == pd.Timestamp(
            "2020-01-01", tz="UTC"
        )

    else:
        assert info["train_start"] == pd.Timestamp(
            "2015-01-01", tz="UTC"
        )


def test_unexpected_empty_block_rejected(
    validation_data,
    validation_blocks,
):

    data = validation_data.copy()

    mask = data["decision_time"].between(
        pd.Timestamp("2022-06-01", tz="UTC"),
        pd.Timestamp("2022-07-01", tz="UTC"),
        inclusive="left",
    )

    data.loc[mask, "label_7"] = pd.NA
    data.loc[mask, "target_time_7"] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Unexpected empty block",
    ):
        build_schedule(
            validation_config("rolling"),
            data,
            validation_blocks,
        )


def test_invalid_window_type():

    with pytest.raises(ValueError):
        validation_config("random")