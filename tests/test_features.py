"""Checks for feature values, warm-up, and future-data leakage."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.feature_engineering import (
    build_features,
    FEATURES,
    NUMERIC,
)
from src.target_engineering import add_targets


def make_bars(count=120, flat=False):
    steps = np.arange(count, dtype=float)

    if flat:
        close = np.full(count, 10.0)
    else:
        close = 10 + steps * 0.02 + np.sin(steps / 7)

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-01-01 20:00",
            periods=count,
            freq="4h",
            tz="UTC",
        ),
        "open": close,
        "high": close + 0.1,
        "low": close - 0.1,
        "close": close,
        "volume": steps,
    })


class TestFeatures(unittest.TestCase):
    def test_warmup_schema_and_original_data(self):
        bars = make_bars()
        original = bars.copy(deep=True)

        result = build_features(bars)

        assert_frame_equal(bars, original)

        self.assertEqual(len(result), len(bars) - 36)
        self.assertEqual(len(FEATURES), 18)
        self.assertEqual(len(set(FEATURES)), 18)

        self.assertFalse(
            result[FEATURES].isna().any().any()
        )

        self.assertTrue(
            np.isfinite(
                result[NUMERIC].to_numpy(dtype=float)
            ).all()
        )

        self.assertEqual(
            result.loc[0, "timestamp"],
            bars.loc[36, "timestamp"],
        )

    def test_return_and_lag_values(self):
        bars = make_bars()
        result = build_features(bars)

        self.assertAlmostEqual(
            result.loc[0, "return_0"],
            np.log(
                bars.loc[36, "close"] / bars.loc[35, "close"]
            ),
        )

        self.assertAlmostEqual(
            result.loc[0, "return_lag_6"],
            np.log(
                bars.loc[30, "close"] / bars.loc[29, "close"]
            ),
        )

    def test_future_data_cannot_change_past_features(self):
        bars = make_bars()
        result = build_features(bars)

        # Removing future rows must leave earlier features unchanged.
        prefix = build_features(bars.iloc[:80])

        assert_frame_equal(
            result.iloc[:44].reset_index(drop=True),
            prefix,
        )

        # Changing future prices and volume must also leave them unchanged.
        changed = bars.copy(deep=True)

        changed.loc[
            80:, ["open", "high", "low", "close"]
        ] *= 3

        changed.loc[80:, "volume"] += 1000

        updated = build_features(changed)

        assert_frame_equal(
            result.loc[:43, FEATURES],
            updated.loc[:43, FEATURES],
        )

    def test_flat_prices_and_zero_volume(self):
        bars = make_bars(flat=True)
        bars["volume"] = 0.0

        result = build_features(bars)

        self.assertTrue(result["rsi_14"].eq(50).all())

        self.assertTrue(
            result["bollinger_position"].eq(0.5).all()
        )

        self.assertTrue(result["macd"].eq(0).all())

        self.assertTrue(
            result["volatility_36"].eq(0).all()
        )

        self.assertTrue(
            np.isfinite(
                result[NUMERIC].to_numpy(dtype=float)
            ).all()
        )

    def test_calendar_features_use_decision_time(self):
        result = build_features(make_bars())
        row = result.iloc[0]

        self.assertEqual(row["timestamp"].hour, 20)
        self.assertEqual(row["decision_time"].hour, 0)
        self.assertEqual(row["hour"], "0")

        self.assertEqual(
            row["day_of_week"],
            str(row["decision_time"].day_of_week),
        )

    def test_labels_match_with_or_without_feature_preparation(self):
        bars = make_bars(count=240)

        # Adding features must not change labels for retained candles.
        expected = (
            add_targets(bars)
            .iloc[36:]
            .reset_index(drop=True)
        )

        actual = add_targets(build_features(bars))

        columns = [
            "decision_time",
            "label_1",
            "label_7",
            "label_30",
            "target_time_1",
            "target_time_7",
            "target_time_30",
        ]

        assert_frame_equal(
            actual[columns],
            expected[columns],
        )