"""Tests for the feature set experiment runner."""

import numpy as np
import pandas as pd
import pytest

from src.feature_experiments.runner import load_config

from src.feature_experiments.feature_set_runner import (
    load_feature_sets,
    resolve_features,
    prepare_feature_set,
    check_baseline_alignment,
)


def test_configured_feature_sets():

    sets = load_feature_sets()

    compact = sets["compact"]["features"]
    extended = sets["extended"]["features"]

    assert len(compact) == 6
    assert len(extended) == 9

    assert len(set(compact)) == 6
    assert len(set(extended)) == 9

    assert set(compact).issubset(extended)


def test_all_selected_features_are_registered():

    config = load_config()

    for settings in load_feature_sets().values():

        features = settings["features"]
        resolved = resolve_features(config, features)

        assert list(resolved) == features


@pytest.mark.parametrize(
    "features",
    [
        [],
        ["rsi_31", "rsi_31"],
        ["unknown_feature"],
        ["rsi_999"],
    ],
)
def test_invalid_feature_sets(features):

    with pytest.raises(ValueError):

        resolve_features(
            load_config(),
            features,
        )


@pytest.mark.parametrize(
    "set_name",
    ["compact", "extended"],
)
def test_feature_set_preparation(set_name):

    config = load_config()
    features = load_feature_sets()[set_name]["features"]

    data = prepare_feature_set(config, features)

    assert not data.empty
    assert data["decision_time"].is_unique
    assert data["decision_time"].is_monotonic_increasing

    assert np.isfinite(
        data[features].to_numpy()
    ).all()

    for horizon in config["targets"]["horizons"]:

        assert f"label_{horizon}" in data.columns
        assert f"target_time_{horizon}" in data.columns


def test_baseline_alignment():

    time = pd.date_range(
        "2020-01-01",
        periods=3,
        freq="4h",
        tz="UTC",
    )

    reference = pd.DataFrame({
        "decision_time": time,
        "target_time": time + pd.Timedelta(days=1),
        "y_true": [0, 1, 1],
    })

    test = reference.rename(
        columns={"y_true": "y"}
    ).copy()

    check_baseline_alignment(reference, test)

    test.loc[0, "y"] = 1

    with pytest.raises(AssertionError):
        check_baseline_alignment(reference, test)

@pytest.mark.parametrize(
    "set_name, added_feature",
    [
        ("compact_plus_sma12", "distance_sma_12"),
        ("compact_plus_return12", "simple_return_12"),
        ("compact_plus_return133", "simple_return_133"),
    ],
)
def test_forward_selection_feature_sets(
    set_name, added_feature
):

    sets = load_feature_sets()

    compact = sets["compact"]["features"]
    selected = sets[set_name]["features"]

    # Each experiment must add exactly one feature.
    assert len(selected) == len(compact) + 1
    assert set(compact).issubset(selected)
    assert set(selected) - set(compact) == {added_feature}



@pytest.mark.parametrize(
    "set_name, added_feature",
    [
        ("forward_r2_plus_return12", "simple_return_12"),
        ("forward_r2_plus_sma12", "distance_sma_12"),
    ],
)
def test_forward_round_two(set_name, added_feature):

    sets = load_feature_sets()

    base = sets["compact_plus_return133"]["features"]
    selected = sets[set_name]["features"]

    # Keep the winning features and add only one.
    assert len(base) == 7
    assert len(selected) == 8
    assert set(base).issubset(selected)
    assert set(selected) - set(base) == {added_feature}