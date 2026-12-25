"""Check independent deletions from the six-feature Round 1 winner."""

import pandas as pd
import pytest

from src.feature_experiments.backward_round2 import REFERENCE, check_grid, compare, exclude_2017
from src.feature_experiments.feature_set_runner import load_feature_sets


START = [
    "rsi_31", "distance_sma_36", "volatility_133",
    "candle_body_1", "simple_return_93", "simple_return_133",
]
PREFIX = "backward_r2_without_"


def test_round2_covers_the_round1_winner_exactly_once():
    sets = load_feature_sets()
    assert sets["backward_without_volume_relative_31"]["features"] == START
    assert {k for k in sets if k.startswith(PREFIX)} == {PREFIX + f for f in START}


@pytest.mark.parametrize("removed", START)
def test_round2_removes_only_the_named_feature(removed):
    features = load_feature_sets()[PREFIX + removed]["features"]
    assert len(features) == len(set(features)) == 5
    assert features == [f for f in START if f != removed]


def test_comparison_weights_pairs_equally_and_uses_percentage_points():
    rows = pd.DataFrame({
        "feature_set": [REFERENCE, REFERENCE, "candidate", "candidate"],
        "horizon_days": [1, 7, 7, 1],
        "n_rows": [100, 50, 50, 100],
        "balanced_accuracy": [0.55, 0.50, 0.54, 0.53],
        "accuracy": 0.55, "roc_auc": 0.56, "f1": 0.54,
    })
    overall = compare(rows, []).set_index("feature_set")
    assert overall.loc["candidate", "ba_change_pp"] == pytest.approx(1.0)
    horizons = compare(rows, ["horizon_days"]).set_index(["feature_set", "horizon_days"])
    assert horizons.loc[("candidate", 1), "ba_change_pp"] == pytest.approx(-2.0)
    assert horizons.loc[("candidate", 7), "ba_change_pp"] == pytest.approx(4.0)


def test_evaluation_grid_rejects_missing_and_repeated_pairs():
    grid = {"model": ["svm", "xgboost"], "horizon_days": [1, 7]}
    rows = pd.DataFrame({"model": ["svm", "xgboost", "svm", "xgboost"],
                         "horizon_days": [7, 1, 1, 7]})
    check_grid(rows, grid, "full")
    with pytest.raises(ValueError, match="grid"):
        check_grid(rows.iloc[:-1], grid, "missing")
    with pytest.raises(ValueError, match="grid"):
        check_grid(rows.iloc[[0, 1, 2, 2]], grid, "duplicate")


def test_exclusion_uses_decision_year_and_repools_predictions(tmp_path):
    # A December 2016 decision with a January 2017 target must be retained.
    decisions = pd.date_range("2016-12-31", periods=5, freq="YE", tz="UTC")
    pd.DataFrame({
        "decision_time": decisions,
        "target_time": decisions + pd.Timedelta(days=1),
        "model": "svm", "horizon_days": 1,
        "y_true": [0, 1, 1, 0, 1], "y_pred": [0, 0, 1, 0, 1],
        "score": [0.1, 0.1, 0.8, 0.2, 0.9],
    }).assign(
        decision_time=lambda df: df.decision_time.where(
            df.decision_time.dt.year != 2020, pd.Timestamp("2020-12-29", tz="UTC")
        ),
        target_time=lambda df: df.decision_time + pd.Timedelta(days=1),
    ).to_csv(tmp_path / "predictions.csv", index=False)
    result = exclude_2017(tmp_path).iloc[0]
    assert result.n_rows == 4
    assert result.balanced_accuracy == result.roc_auc == result.f1 == result.accuracy == 1
    data = pd.read_csv(tmp_path / "predictions.csv")
    data.loc[4, "target_time"] = "2021-01-01 00:00:00+00:00"
    data.to_csv(tmp_path / "predictions.csv", index=False)
    with pytest.raises(ValueError, match="screening dates"):
        exclude_2017(tmp_path)
