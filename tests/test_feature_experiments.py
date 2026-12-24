
import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_predictions

from src.feature_experiments.runner import (
    always_up_predictions,
)


def make_test_frame(labels):

    times = pd.date_range(
        "2020-01-01",
        periods=len(labels),
        freq="4h",
        tz="UTC",
    )

    return pd.DataFrame({
        "decision_time": times,
        "target_time": times + pd.Timedelta(days=1),
        "y": labels,
    })


def test_always_up_predictions():

    test = make_test_frame([0, 1, 1, 0])

    predictions = always_up_predictions(test, 1)

    assert len(predictions) == len(test)
    assert predictions["y_pred"].eq(1).all()
    assert predictions["score"].eq(1.0).all()
    assert predictions["model"].eq("always_up").all()

    np.testing.assert_array_equal(
        predictions["y_true"],
        test["y"],
    )


def test_always_up_metrics():

    test = make_test_frame([0, 1, 1, 1])

    predictions = always_up_predictions(test, 1)
    metrics = evaluate_predictions(predictions)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_metrics(label):

    test = make_test_frame([label] * 4)

    predictions = always_up_predictions(test, 1)
    metrics = evaluate_predictions(predictions)

    assert np.isnan(metrics["balanced_accuracy"])
    assert np.isnan(metrics["roc_auc"])
    assert metrics["accuracy"] == pytest.approx(float(label))

from src.feature_experiments.features import (
    build_simple_return,
)


def test_simple_return_values():

    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-01-01",
            periods=4,
            freq="4h",
            tz="UTC",
        ),
        "close": [100.0, 110.0, 99.0, 99.0],
    })

    result = build_simple_return(df, period=1)

    expected = [np.nan, 0.10, -0.10, 0.0]

    np.testing.assert_allclose(
        result["simple_return_1"],
        expected,
        equal_nan=True,
    )

    assert "simple_return_1" not in df.columns
    assert len(result) == len(df)


def test_simple_return_period():

    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-01-01",
            periods=4,
            freq="4h",
            tz="UTC",
        ),
        "close": [100.0, 110.0, 120.0, 132.0],
    })

    result = build_simple_return(df, period=2)

    expected = [np.nan, np.nan, 0.20, 0.20]

    np.testing.assert_allclose(
        result["simple_return_2"],
        expected,
        equal_nan=True,
    )


def test_simple_return_no_future_leakage():

    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-01-01",
            periods=4,
            freq="4h",
            tz="UTC",
        ),
        "close": [100.0, 110.0, 120.0, 130.0],
    })

    original = build_simple_return(df)

    changed = df.copy()
    changed.loc[3, "close"] = 1000.0

    modified = build_simple_return(changed)

    np.testing.assert_allclose(
        original["simple_return_1"].iloc[:3],
        modified["simple_return_1"].iloc[:3],
        equal_nan=True,
    )


@pytest.mark.parametrize("period", [0, -1, 1.5, True])
def test_invalid_return_period(period):

    df = pd.DataFrame({"close": [100.0, 110.0]})

    with pytest.raises(ValueError):
        build_simple_return(df, period=period)
