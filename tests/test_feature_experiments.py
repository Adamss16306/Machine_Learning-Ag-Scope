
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


from src.feature_experiments.features import build_feature


def make_price_frame(prices):
    """Create sample candles for feature tests."""

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-01-01",
            periods=len(prices),
            freq="4h",
            tz="UTC",
        ),
        "close": prices,
    })


def test_rsi_values():

    df = make_price_frame(
        [100.0, 102.0, 101.0, 104.0]
    )

    result = build_feature(df, "rsi", 2)

    expected = [
        np.nan,
        np.nan,
        100 / 1.5,
        200 / 2.25,
    ]

    np.testing.assert_allclose(
        result["rsi_2"],
        expected,
        equal_nan=True,
    )


def test_rsi_different_period():

    df = make_price_frame(
        [100.0, 102.0, 101.0, 104.0]
    )

    result = build_feature(df, "rsi", 3)

    expected = [
        np.nan,
        np.nan,
        np.nan,
        100 * 17 / 19,
    ]

    np.testing.assert_allclose(
        result["rsi_3"],
        expected,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "prices, expected",
    [
        ([100.0, 101.0, 102.0, 103.0], 100.0),
        ([103.0, 102.0, 101.0, 100.0], 0.0),
        ([100.0, 100.0, 100.0, 100.0], 50.0),
    ],
)
def test_rsi_edge_cases(prices, expected):

    df = make_price_frame(prices)

    result = build_feature(df, "rsi", 2)

    assert result["rsi_2"].iloc[-1] == pytest.approx(
        expected
    )


def test_distance_sma_values():

    df = make_price_frame(
        [100.0, 110.0, 90.0, 120.0]
    )

    result = build_feature(df, "distance_sma", 2)

    expected = [
        np.nan,
        5 / 105,
        -10 / 100,
        15 / 105,
    ]

    np.testing.assert_allclose(
        result["distance_sma_2"],
        expected,
        equal_nan=True,
    )


def test_distance_sma_different_period():

    df = make_price_frame(
        [100.0, 110.0, 90.0, 120.0]
    )

    result = build_feature(df, "distance_sma", 3)

    expected = [
        np.nan,
        np.nan,
        -0.1,
        0.125,
    ]

    np.testing.assert_allclose(
        result["distance_sma_3"],
        expected,
        equal_nan=True,
    )


def test_distance_sma_flat_prices():

    df = make_price_frame([100.0] * 5)

    result = build_feature(df, "distance_sma", 3)

    expected = [
        np.nan,
        np.nan,
        0.0,
        0.0,
        0.0,
    ]

    np.testing.assert_allclose(
        result["distance_sma_3"],
        expected,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "feature", ["rsi", "distance_sma"]
)
@pytest.mark.parametrize(
    "period", [0, -1, 1.5, True]
)
def test_invalid_feature_period(feature, period):

    df = make_price_frame([100.0, 110.0])

    with pytest.raises(ValueError):
        build_feature(df, feature, period)


@pytest.mark.parametrize(
    "feature", ["rsi", "distance_sma"]
)
@pytest.mark.parametrize(
    "price", [0.0, -1.0, np.nan, np.inf]
)
def test_invalid_feature_price(feature, price):

    df = make_price_frame(
        [100.0, price, 110.0]
    )

    with pytest.raises(ValueError):
        build_feature(df, feature, 2)


@pytest.mark.parametrize(
    "feature", ["rsi", "distance_sma"]
)
def test_feature_preserves_input(feature):

    df = make_price_frame(
        [100.0, 102.0, 101.0, 104.0]
    )

    original = df.copy(deep=True)

    result = build_feature(df, feature, 2)

    pd.testing.assert_frame_equal(df, original)

    pd.testing.assert_frame_equal(
        result[df.columns],
        original,
    )

    assert f"{feature}_2" in result.columns
    assert len(result) == len(df)


@pytest.mark.parametrize(
    "feature", ["rsi", "distance_sma"]
)
def test_feature_no_future_leakage(feature):

    df = make_price_frame(
        [100.0, 102.0, 101.0, 104.0, 105.0]
    )

    original = build_feature(df, feature, 2)

    changed = df.copy()
    changed.loc[4, "close"] = 1000.0

    modified = build_feature(changed, feature, 2)

    column = f"{feature}_2"

    # Changing a future candle must not affect earlier values.
    np.testing.assert_allclose(
        original[column].iloc[:4],
        modified[column].iloc[:4],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "feature", ["rsi", "distance_sma"]
)
def test_feature_invalid_timestamps(feature):

    df = make_price_frame(
        [100.0, 102.0, 101.0]
    )

    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]

    with pytest.raises(ValueError):
        build_feature(df, feature, 2)


@pytest.fixture
def candles():
    return pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=4, freq="4h", tz="UTC"),
        "high": [11.0, 15.0, 10.0, 9.0],
        "low": [9.0, 13.0, 8.0, 9.0],
        "close": [10.0, 14.0, 9.0, 9.0],
        "volume": [0.0, 1.0, 3.0, 0.0],
    }, index=[2, 4, 6, 8])


def test_volume_relative_values(candles):
    # log1p(volume) in units of log(2) is [0, 1, 2, 0].
    result = build_feature(candles, "volume_relative", 2)
    np.testing.assert_allclose(
        result["volume_relative_2"], np.log(2) * np.array([np.nan, 0.5, 0.5, -1])
    )
    result = build_feature(candles, "volume_relative", 3)
    np.testing.assert_allclose(
        result["volume_relative_3"], [np.nan, np.nan, np.log(2), -np.log(2)]
    )


def test_atr_includes_gaps_and_normalizes_after_smoothing(candles):
    # True ranges include an upward gap and a downward gap.
    result = build_feature(candles, "atr", 1)
    np.testing.assert_allclose(result["atr_1"], [2 / 10, 5 / 14, 6 / 9, 0])
    result = build_feature(candles, "atr", 2)
    np.testing.assert_allclose(
        result["atr_2"], [np.nan, 3.5 / 14, 4.75 / 9, 2.375 / 9]
    )


@pytest.mark.parametrize("feature", ["volume_relative", "atr"])
def test_flat_candles_and_warmup(candles, feature):
    candles[["high", "low", "close"]] = 10.0
    candles["volume"] = 0.0
    result = build_feature(candles, feature, 3)
    np.testing.assert_allclose(result[f"{feature}_3"], [np.nan, np.nan, 0, 0])
    assert build_feature(candles, feature, 6)[f"{feature}_6"].isna().all()


@pytest.mark.parametrize("feature", ["volume_relative", "atr"])
def test_window_preserves_input_and_uses_only_past_and_current(candles, feature):
    original = candles.copy()
    result = build_feature(candles, feature, 2)
    pd.testing.assert_frame_equal(candles, original)
    assert list(result) == [*original.columns, f"{feature}_2"]
    pd.testing.assert_frame_equal(result[original.columns], original)
    prefix = build_feature(candles.iloc[:-1], feature, 2)
    pd.testing.assert_frame_equal(result.iloc[:-1], prefix)


@pytest.mark.parametrize("feature", ["volume_relative", "atr"])
@pytest.mark.parametrize("period", [0, -1, 1.5, True, "2"])
def test_invalid_window_period(candles, feature, period):
    with pytest.raises(ValueError, match="positive integer"):
        build_feature(candles, feature, period)


@pytest.mark.parametrize("feature", ["volume_relative", "atr"])
def test_invalid_window_timestamps(candles, feature):
    with pytest.raises(ValueError, match="Timestamps"):
        build_feature(candles.iloc[::-1], feature, 2)
    candles.loc[4, "timestamp"] = candles.loc[2, "timestamp"]
    with pytest.raises(ValueError, match="Timestamps"):
        build_feature(candles, feature, 2)
    candles.loc[4, "timestamp"] = pd.NaT
    with pytest.raises(ValueError, match="Timestamps"):
        build_feature(candles, feature, 2)


@pytest.mark.parametrize("feature, column, value", [
    ("volume_relative", "volume", -1),
    ("volume_relative", "volume", np.inf),
    ("volume_relative", "volume", np.nan),
    ("atr", "close", 0),
    ("atr", "close", np.nan),
    ("atr", "high", np.inf),
    ("atr", "high", 9),
    ("atr", "low", 11),
    ("atr", "low", -1),
])
def test_invalid_feature_inputs(candles, feature, column, value):
    candles.loc[2, column] = value
    with pytest.raises(ValueError):
        build_feature(candles, feature, 2)
