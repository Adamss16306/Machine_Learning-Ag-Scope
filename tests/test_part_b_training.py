"""Checks for fitted checkpoints, resume behavior, and failed writes."""

import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import NUMERIC
from src.part_b.training import train_and_checkpoint


def make_training_data(count=48):
    steps = np.arange(count, dtype=float)

    train = pd.DataFrame({
        column: steps + position * 0.1
        for position, column in enumerate(NUMERIC)
    })

    train["hour"] = np.where(
        steps % 2 == 0, "0", "4"
    )

    train["day_of_week"] = np.where(
        steps % 3 == 0, "0", "1"
    )

    times = pd.date_range(
        "2020-01-01",
        periods=count,
        freq="D",
        tz="UTC",
    )

    train["decision_time"] = times
    train["target_time"] = (
        times + pd.Timedelta(days=1)
    )
    train["y"] = (steps % 2).astype(int)

    return train


def fit_small(
    train,
    folder,
    grid=None,
    validation_fraction=None,
):
    if grid is None:
        grid = {
            "model__var_smoothing": [1e-9],
        }

    return train_and_checkpoint(
        "naive_bayes",
        train,
        1,
        folder,
        n_splits=3,
        n_jobs=1,
        verbose=0,
        param_grid=grid,
        validation_fraction=validation_fraction,
    )


class TestTraining(unittest.TestCase):
    def test_checkpoint_contains_fitted_pipeline(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            bundle, path, resumed = fit_small(
                train, folder
            )

            self.assertTrue(path.exists())
            self.assertFalse(resumed)

            self.assertEqual(
                bundle["train_rows"], len(train)
            )
            self.assertEqual(bundle["cv_folds"], 3)

            saved = joblib.load(path)

            scaler = (
                saved["pipeline"]
                .named_steps["prep"]
                .named_transformers_["numeric"]
                .named_steps["scale"]
            )

            # The final pipeline is fitted on the full training frame.
            self.assertAlmostEqual(
                scaler.mean_[0],
                train["return_0"].mean(),
            )

            self.assertEqual(
                saved["best_params"],
                bundle["best_params"],
            )

    def test_matching_checkpoint_skips_tuning(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            first, path, _ = fit_small(train, folder)

            with patch(
                "src.part_b.training.tune_model",
                side_effect=AssertionError("Retuned"),
            ):
                second, reused_path, resumed = fit_small(
                    train, folder
                )

            self.assertTrue(resumed)
            self.assertEqual(path, reused_path)

            self.assertEqual(
                first["signature"],
                second["signature"],
            )

    def test_changed_data_creates_another_checkpoint(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            _, first_path, _ = fit_small(
                train, folder
            )

            changed = train.copy(deep=True)
            changed.loc[0, "return_0"] += 10

            _, second_path, resumed = fit_small(
                changed, folder
            )

            self.assertFalse(resumed)

            self.assertNotEqual(
                first_path, second_path
            )

    def test_changed_grid_creates_another_checkpoint(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            _, first_path, _ = fit_small(
                train, folder
            )

            _, second_path, resumed = fit_small(
                train,
                folder,
                {"model__var_smoothing": [1e-7]},
            )

            self.assertFalse(resumed)

            self.assertNotEqual(
                first_path, second_path
            )

    def test_mismatched_metadata_is_rejected(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            bundle, path, _ = fit_small(
                train, folder
            )

            bundle["signature"] = "wrong"
            joblib.dump(bundle, path)

            with self.assertRaisesRegex(
                ValueError, "metadata"
            ):
                fit_small(train, folder)

    def test_failed_write_leaves_no_completed_checkpoint(self):
        def fail_dump(bundle, path, **kwargs):
            Path(path).write_bytes(b"partial data")
            raise OSError("Simulated write failure")

        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "src.part_b.training.joblib.dump",
                side_effect=fail_dump,
            ):
                with self.assertRaises(OSError):
                    fit_small(
                        make_training_data(),
                        folder,
                    )

            self.assertEqual(
                list(Path(folder).iterdir()),
                [],
            )
    def test_inner_holdout_final_training(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            bundle, path, resumed = fit_small(
                train,
                folder,
                validation_fraction=0.20,
            )

            self.assertTrue(path.exists())
            self.assertFalse(resumed)

            self.assertEqual(
                bundle["cv_folds"], 1
            )

            self.assertEqual(
                bundle["validation_method"],
                "inner_holdout",
            )

            self.assertEqual(
                bundle["validation_fraction"],
                0.20,
            )

            self.assertEqual(
                bundle["train_rows"],
                len(train),
            )

            saved = joblib.load(path)

            scaler = (
                saved["pipeline"]
                .named_steps["prep"]
                .named_transformers_["numeric"]
                .named_steps["scale"]
            )

            self.assertAlmostEqual(
                scaler.mean_[0],
                train["return_0"].mean(),
            )
    def test_validation_method_changes_checkpoint(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            first, first_path, _ = fit_small(
                train,
                folder,
            )

            second, second_path, resumed = fit_small(
                train,
                folder,
                validation_fraction=0.20,
            )

            self.assertFalse(resumed)

            self.assertNotEqual(
                first_path,
                second_path,
            )

            self.assertNotEqual(
                first["signature"],
                second["signature"],
            )

    def test_inner_holdout_checkpoint_resume(self):
        train = make_training_data()

        with tempfile.TemporaryDirectory() as folder:
            first, path, _ = fit_small(
                train,
                folder,
                validation_fraction=0.20,
            )

            with patch(
                    "src.part_b.training.tune_model",
                    side_effect=AssertionError("Retuned"),
            ):
                second, reused_path, resumed = fit_small(
                    train,
                    folder,
                    validation_fraction=0.20,
                )

            self.assertTrue(resumed)

            self.assertEqual(
                path,
                reused_path,
            )

            self.assertEqual(
                first["signature"],
                second["signature"],
            )