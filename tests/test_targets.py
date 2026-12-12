import unittest

import numpy as np
import pandas as pd

from src import HORIZONS
from src.feature_engineering import FEATURES, build_features
from src.preprocessing import make_preprocessor
from src.target_engineering import add_targets, horizon_frame


class TargetsTest(unittest.TestCase):
    def test_calendar_horizons_and_unavailable_targets(self):
        start = pd.Timestamp("2024-01-05 20:00", tz="UTC")
        bars = pd.DataFrame({
            "timestamp": start + pd.to_timedelta([0, 20, 52, 168, 716, 724], unit="h"),
            "close": [25, 31, 30, 25, 32, 20],
        })
        features = bars.loc[[0, 5], ["timestamp"]].copy()
        targets = add_targets(features, bars)

        expected = {1: (2, 1), 7: (3, 0), 30: (5, 0)}
        self.assertEqual(set(expected), set(HORIZONS))
        for days, (target_bar, label) in expected.items():
            with self.subTest(days=days):
                self.assertEqual(targets.loc[0, f"target_time_{days}"], bars.loc[target_bar, "timestamp"])
                self.assertEqual(targets.loc[0, f"label_{days}"], label)
                self.assertTrue(pd.isna(targets.loc[5, f"target_time_{days}"]))
                self.assertTrue(pd.isna(targets.loc[5, f"label_{days}"]))
                self.assertEqual(horizon_frame(targets, days)["y"].tolist(), [label])

        self.assertTrue(pd.isna(targets.loc[0, "previous_30"]))
        self.assertEqual(targets.loc[5, "previous_30"], 0)

    def test_features_use_only_current_and_earlier_bars(self):
        close = np.arange(100, 160, dtype=float)
        bars = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=len(close), freq="4h", tz="UTC"),
            "close": close,
            "high": close + 1,
            "low": close - 1,
            "volume": 10.0,
        })
        features = build_features(bars)
        self.assertEqual(features.columns.tolist(), ["timestamp", *FEATURES])
        self.assertTrue(build_features(bars.iloc[:36]).empty)
        self.assertEqual(features.loc[0, "timestamp"], bars.loc[36, "timestamp"])
        self.assertAlmostEqual(features.loc[0, "return_0"], np.log(close[36] / close[35]))

        prefix_features = build_features(bars.iloc[:48])
        pd.testing.assert_frame_equal(features.iloc[:len(prefix_features)], prefix_features)

    def test_preprocessing_uses_only_rows_given_to_fit(self):
        fitted_on = pd.DataFrame({"x": [1.0, 3.0], "hour": ["0", "4"]})
        future = pd.DataFrame({"x": [100.0], "hour": ["8"]})
        preprocessor = make_preprocessor(["x"], ["hour"])
        preprocessor.fit(fitted_on)

        encoded = preprocessor.transform(future)
        np.testing.assert_allclose(encoded, [[98.0, 0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
