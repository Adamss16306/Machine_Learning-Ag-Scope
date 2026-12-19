"""Checks for horizon filtering, chronological splits, and purged CV."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data_splitter import (
    horizon_frame,
    chronological_split,
    expanding_cv,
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