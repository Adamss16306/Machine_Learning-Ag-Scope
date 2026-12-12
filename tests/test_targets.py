"""Checks for calendar-based direction labels."""

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.target_engineering import add_targets


def make_bars(times, prices):
    return pd.DataFrame({
        "timestamp": pd.to_datetime(times, utc=True),
        "close": prices,
    })


class TestTargets(unittest.TestCase):
    def test_up_down_equal_and_unknown(self):
        bars = make_bars(
            [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
            ],
            [10.0, 12.0, 9.0, 9.0],
        )

        result = add_targets(bars, horizons=(1,))

        # Check rising, falling, and equal future prices.
        self.assertEqual(
            result["label_1"].iloc[:3].tolist(),
            [1, 0, 0],
        )

        # The last candle has no future outcome.
        self.assertTrue(
            pd.isna(result["label_1"].iloc[-1])
        )
        self.assertTrue(
            pd.isna(result["target_time_1"].iloc[-1])
        )

    def test_gap_uses_next_available_close(self):
        bars = make_bars(
            ["2026-01-02 16:00", "2026-01-05 00:00"],
            [10.0, 12.0],
        )

        result = add_targets(bars, horizons=(1,))

        # The requested horizon falls inside a gap.
        self.assertEqual(result.loc[0, "label_1"], 1)

        self.assertEqual(
            result.loc[0, "target_time_1"],
            pd.Timestamp("2026-01-05 04:00", tz="UTC"),
        )

    def test_horizon_starts_at_current_close(self):
        bars = make_bars(
            [
                "2026-01-01 00:00",
                "2026-01-01 20:00",
                "2026-01-02 04:00",
            ],
            [10.0, 5.0, 15.0],
        )

        result = add_targets(bars, horizons=(1,))

        self.assertEqual(
            result.loc[0, "decision_time"],
            pd.Timestamp("2026-01-01 04:00", tz="UTC"),
        )

        # Jan 2 at 00:00 is before the requested Jan 2 at 04:00.
        self.assertEqual(
            result.loc[0, "target_time_1"],
            pd.Timestamp("2026-01-02 08:00", tz="UTC"),
        )

        self.assertEqual(result.loc[0, "label_1"], 1)

    def test_separate_calendar_horizons(self):
        bars = make_bars(
            pd.date_range(
                "2026-01-01",
                periods=31,
                freq="D",
                tz="UTC",
            ),
            list(range(1, 32)),
        )

        result = add_targets(bars)

        for horizon, count in ((1, 30), (7, 24), (30, 1)):
            with self.subTest(horizon=horizon):
                self.assertEqual(
                    result[f"label_{horizon}"].notna().sum(),
                    count,
                )

                self.assertEqual(
                    result.loc[0, f"label_{horizon}"],
                    1,
                )

                self.assertEqual(
                    result.loc[0, f"target_time_{horizon}"],
                    pd.Timestamp("2026-01-01 04:00", tz="UTC")
                    + pd.Timedelta(days=horizon),
                )

    def test_original_data_and_index_are_preserved(self):
        bars = make_bars(
            ["2026-01-01", "2026-01-02"],
            [10.0, 11.0],
        )

        bars.index = [20, 40]
        original = bars.copy(deep=True)

        result = add_targets(bars)

        assert_frame_equal(bars, original)

        self.assertEqual(result.index.tolist(), [20, 40])
        self.assertEqual(len(result), len(bars))

    def test_invalid_time_order_is_rejected(self):
        bars = make_bars(
            ["2026-01-02", "2026-01-01"],
            [10.0, 11.0],
        )

        with self.assertRaises(ValueError):
            add_targets(bars)