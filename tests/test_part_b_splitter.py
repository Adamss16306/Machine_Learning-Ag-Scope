"""Checks for horizon filtering, chronological splits, and purged CV."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.part_b.data_splitter import (
    horizon_frame,
    chronological_split,
    expanding_cv,
    walk_forward_blocks,
    walk_forward_split,
    inner_holdout,
)

def make_data(count=200, horizon=7):
    times = pd.date_range(
        "2020-01-01",
        periods=count,
        freq="D",
        tz="UTC",
    )

    data = pd.DataFrame({
        "decision_time": times,
        f"label_{horizon}": pd.array(
            np.arange(count) % 2,
            dtype="Int64",
        ),
        f"target_time_{horizon}": (
            times + pd.Timedelta(days=horizon)
        ),
    })

    # Final rows have not reached their future outcomes yet.
    data.loc[
        count - horizon:, f"label_{horizon}"
    ] = pd.NA

    data.loc[
        count - horizon:, f"target_time_{horizon}"
    ] = pd.NaT

    return data


class TestSplitter(unittest.TestCase):
    def test_horizon_filtering_preserves_input(self):
        data = make_data()
        original = data.copy(deep=True)

        frame = horizon_frame(data, 7)

        assert_frame_equal(data, original)

        self.assertEqual(len(frame), 193)

        self.assertFalse(
            frame[["y", "target_time"]].isna().any().any()
        )

    def test_inconsistent_label_availability_is_rejected(self):
        data = make_data()
        data.loc[0, "target_time_7"] = pd.NaT

        with self.assertRaises(ValueError):
            horizon_frame(data, 7)

    def test_chronological_split_and_boundary_purging(self):
        frame = horizon_frame(make_data(), 7)

        train, test, info = chronological_split(frame)

        self.assertEqual(info["train_candidates"], 135)
        self.assertEqual(info["purged_rows"], 7)
        self.assertEqual(len(train), 128)
        self.assertEqual(len(test), 58)

        self.assertLess(
            train["decision_time"].max(),
            test["decision_time"].min(),
        )

        self.assertTrue(
            train["target_time"].lt(
                test.loc[0, "decision_time"]
            ).all()
        )

        # The selected test rows must remain unchanged.
        assert_frame_equal(
            test,
            frame.iloc[135:].reset_index(drop=True),
        )

    def test_five_purged_expanding_folds(self):
        frame = horizon_frame(
            make_data(count=600, horizon=30),
            30,
        )

        train, test, _ = chronological_split(frame)
        folds = expanding_cv(train)

        self.assertEqual(len(folds), 5)

        previous_train = set()
        previous_validation = set()

        for train_ids, valid_ids in folds:
            with self.subTest(
                validation_start=int(valid_ids[0])
            ):
                boundary = train.iloc[
                    valid_ids[0]
                ]["decision_time"]

                self.assertTrue(
                    train.iloc[train_ids]["target_time"]
                    .lt(boundary)
                    .all()
                )

                self.assertLess(
                    train_ids.max(),
                    valid_ids.min(),
                )

                # Training expands without removing earlier retained rows.
                self.assertTrue(
                    previous_train.issubset(set(train_ids))
                )

                self.assertGreater(
                    len(train_ids),
                    len(previous_train),
                )

                self.assertFalse(
                    previous_validation.intersection(valid_ids)
                )

                self.assertLess(
                    train.iloc[valid_ids]["decision_time"].max(),
                    test["decision_time"].min(),
                )

                previous_train = set(train_ids)
                previous_validation.update(valid_ids)

    def test_empty_training_after_purging_is_rejected(self):
        frame = horizon_frame(
            make_data(count=40, horizon=30),
            30,
        )

        with self.assertRaisesRegex(
            ValueError, "No training rows"
        ):
            chronological_split(frame)

    def test_single_class_training_is_rejected(self):
        data = make_data()

        data.loc[
            data["label_7"].notna(), "label_7"
        ] = 0

        frame = horizon_frame(data, 7)

        with self.assertRaisesRegex(
            ValueError, "both classes"
        ):
            chronological_split(frame)

    def test_unsorted_or_duplicate_times_are_rejected(self):
        data = make_data()

        invalid_frames = (
            data.iloc[::-1],
            pd.concat([data, data.iloc[[0]]]),
        )

        for invalid in invalid_frames:
            with self.subTest(rows=len(invalid)):
                with self.assertRaises(ValueError):
                    horizon_frame(invalid, 7)

    def test_invalid_split_fraction_is_rejected(self):
        frame = horizon_frame(make_data(), 7)

        for fraction in (0, 1, -0.1, 1.1):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    chronological_split(
                        frame,
                        train_fraction=fraction,
                    )
    def test_walk_forward_blocks(self):
        blocks = walk_forward_blocks(
            first_test_date="2016-01-01",
            end_test_date="2026-12-01",
            final_test_start="2026-10-01",
            test_months=1,
            step_months=1,
        )

        self.assertEqual(len(blocks), 130)

        self.assertEqual(
            blocks[0],
            (
                pd.Timestamp("2016-01-01", tz="UTC"),
                pd.Timestamp("2016-02-01", tz="UTC"),
            ),
        )

        self.assertEqual(
            blocks[-1],
            (
                pd.Timestamp("2026-10-01", tz="UTC"),
                pd.Timestamp("2026-12-01", tz="UTC"),
            ),
        )

        for i in range(len(blocks) - 1):
            self.assertEqual(
                blocks[i][1],
                blocks[i + 1][0],
            )


    def test_walk_forward_split(self):
        dates = pd.date_range(
            "2015-01-01",
            "2016-04-01",
            freq="4h",
            tz="UTC",
        )

        frame = pd.DataFrame({
            "decision_time": dates,
            "target_time": dates + pd.Timedelta(days=7),
            "y": np.arange(len(dates)) % 2,
        })

        original = frame.copy(deep=True)

        expanding_train, expanding_test, expanding_info = (
            walk_forward_split(
                frame=frame,
                test_start="2016-03-01",
                test_end="2016-04-01",
                window_type="expanding",
                start_date="2015-01-01",
            )
        )

        rolling_train, rolling_test, rolling_info = (
            walk_forward_split(
                frame=frame,
                test_start="2016-03-01",
                test_end="2016-04-01",
                window_type="rolling",
                start_date="2015-01-01",
                rolling_months=12,
            )
        )

        self.assertEqual(
            expanding_info["train_start"],
            pd.Timestamp("2015-01-01", tz="UTC"),
        )

        self.assertEqual(
            rolling_info["train_start"],
            pd.Timestamp("2015-03-01", tz="UTC"),
        )

        self.assertEqual(len(expanding_train), 2508)
        self.assertEqual(len(rolling_train), 2154)

        self.assertEqual(expanding_info["purged_rows"], 42)
        self.assertEqual(rolling_info["purged_rows"], 42)

        self.assertEqual(len(expanding_test), 186)
        self.assertEqual(len(rolling_test), 186)

        assert_frame_equal(expanding_test, rolling_test)

        test_start = pd.Timestamp("2016-03-01", tz="UTC")
        test_end = pd.Timestamp("2016-04-01", tz="UTC")

        for train in (expanding_train, rolling_train):
            self.assertTrue(
                train["target_time"].lt(test_start).all()
            )

        self.assertTrue(
            expanding_test["decision_time"].ge(test_start).all()
        )

        self.assertTrue(
            expanding_test["decision_time"].lt(test_end).all()
        )

        assert_frame_equal(frame, original)
    def test_inner_holdout(self):
        dates = pd.date_range(
            "2015-01-01",
            periods=1000,
            freq="4h",
            tz="UTC",
        )

        frame = pd.DataFrame({
            "decision_time": dates,
            "target_time": dates + pd.Timedelta(days=7),
            "y": np.arange(len(dates)) % 2,
        })

        original = frame.copy(deep=True)

        train_indices, val_indices = inner_holdout(
            frame,
            validation_fraction=0.20,
        )

        self.assertEqual(len(train_indices), 758)
        self.assertEqual(len(val_indices), 200)

        purged_rows = (
            len(frame)
            - len(train_indices)
            - len(val_indices)
        )

        self.assertEqual(purged_rows, 42)

        self.assertEqual(
            len(np.intersect1d(train_indices, val_indices)),
            0,
        )

        self.assertLess(
            train_indices.max(),
            val_indices.min(),
        )

        validation_start = frame.iloc[
            val_indices[0]
        ]["decision_time"]

        self.assertTrue(
            frame.iloc[train_indices]["target_time"]
            .lt(validation_start)
            .all()
        )

        np.testing.assert_array_equal(
            val_indices,
            np.arange(800, 1000),
        )

        assert_frame_equal(frame, original)

    def test_invalid_walk_forward_blocks(self):
        for test_months, step_months in (
            (0, 1),
            (1, 0),
            (2, 1),
            (1, 2),
        ):
            with self.subTest(
                test_months=test_months,
                step_months=step_months,
            ):
                with self.assertRaises(ValueError):
                    walk_forward_blocks(
                        first_test_date="2016-01-01",
                        end_test_date="2026-12-01",
                        final_test_start="2026-10-01",
                        test_months=test_months,
                        step_months=step_months,
                    )
    def test_invalid_inner_holdout_fraction(self):
        frame = horizon_frame(make_data(), 7)

        for fraction in (0, 1, -0.1, 1.1):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    inner_holdout(
                        frame,
                        validation_fraction=fraction,
                    )


    def test_walk_forward_multiple_horizons(self):
        dates = pd.date_range(
            "2015-01-01",
            "2016-04-01",
            freq="4h",
            tz="UTC",
        )

        for horizon in (1, 7, 30):
            for window_type in ("expanding", "rolling"):

                with self.subTest(
                    horizon=horizon,
                    window_type=window_type,
                ):
                    frame = pd.DataFrame({
                        "decision_time": dates,
                        "target_time": (
                            dates + pd.Timedelta(days=horizon)
                        ),
                        "y": np.arange(len(dates)) % 2,
                    })

                    train, test, info = walk_forward_split(
                        frame=frame,
                        test_start="2016-03-01",
                        test_end="2016-04-01",
                        window_type=window_type,
                        start_date="2015-01-01",
                        rolling_months=12,
                    )

                    self.assertEqual(
                        info["purged_rows"],
                        horizon * 6,
                    )

                    self.assertEqual(len(test), 186)

                    self.assertTrue(
                        train["target_time"]
                        .lt(info["test_start"])
                        .all()
                    )

                    train_ids, val_ids = inner_holdout(
                        train,
                        validation_fraction=0.20,
                    )

                    validation_start = train.iloc[
                        val_ids[0]
                    ]["decision_time"]

                    self.assertTrue(
                        train.iloc[train_ids]["target_time"]
                        .lt(validation_start)
                        .all()
                    )

                    self.assertEqual(
                        len(train) - len(train_ids) - len(val_ids),
                        horizon * 6,
                    )
    def test_empty_walk_forward_training(self):
        frame = horizon_frame(make_data(), 7)

        with self.assertRaisesRegex(
            ValueError, "Empty training window"
        ):
            walk_forward_split(
                frame=frame,
                test_start="2020-01-01",
                test_end="2020-02-01",
                window_type="expanding",
                start_date="2019-01-01",
            )
    def test_walk_forward_empty_after_purging(self):
        frame = horizon_frame(
            make_data(count=100, horizon=30),
            30,
        )

        with self.assertRaisesRegex(
            ValueError, "No training rows"
        ):
            walk_forward_split(
                frame=frame,
                test_start="2020-01-15",
                test_end="2020-02-01",
                window_type="expanding",
                start_date="2020-01-01",
            )
    def test_walk_forward_single_class_training(self):
        frame = horizon_frame(make_data(), 7)

        frame["y"] = 0

        with self.assertRaisesRegex(
            ValueError, "both classes"
        ):
            walk_forward_split(
                frame=frame,
                test_start="2020-04-01",
                test_end="2020-05-01",
                window_type="expanding",
                start_date="2020-01-01",
            )
    def test_inner_holdout_insufficient_rows(self):
        frame = horizon_frame(make_data(), 7)
        frame = frame.iloc[:1].copy()

        with self.assertRaisesRegex(
            ValueError, "Insufficient rows"
        ):
            inner_holdout(
                frame,
                validation_fraction=0.20,
            )