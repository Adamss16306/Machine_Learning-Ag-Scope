"""Checks for tuning selection and training-only preprocessing."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal
from sklearn.preprocessing import StandardScaler

from src.part_b.data_splitter import (
    expanding_cv,
    inner_holdout,
)
from src.feature_engineering import NUMERIC
from src.models import make_pipeline
from src.part_b.tuning import tune_model


def make_training_data(count=48):
    steps = np.arange(count, dtype=float)

    frame = pd.DataFrame({
        column: steps + position * 0.1
        for position, column in enumerate(NUMERIC)
    })

    frame["hour"] = np.where(
        steps % 2 == 0, "0", "4"
    )

    frame["day_of_week"] = np.where(
        steps % 3 == 0, "0", "1"
    )

    times = pd.date_range(
        "2020-01-01",
        periods=count,
        freq="D",
        tz="UTC",
    )

    frame["decision_time"] = times
    frame["target_time"] = (
        times + pd.Timedelta(days=1)
    )
    frame["y"] = (steps % 2).astype(int)

    return frame


class RecordingScaler(StandardScaler):
    fitted_means = []

    def fit(self, X, y=None, sample_weight=None):
        # Record which rows contributed to the fitted statistics.
        type(self).fitted_means.append(
            float(np.asarray(X)[:, 0].mean())
        )

        return super().fit(
            X,
            y,
            sample_weight=sample_weight,
        )


class TestTuning(unittest.TestCase):
    def test_ranked_results_and_input_preservation(self):
        train = make_training_data()
        original = train.copy(deep=True)

        params, results = tune_model(
            "naive_bayes",
            train,
            n_splits=3,
            verbose=0,
            param_grid={
                "model__var_smoothing": [1e-9, 1e-7],
            },
        )

        assert_frame_equal(train, original)

        self.assertEqual(len(results), 2)
        self.assertEqual(
            params, results.loc[0, "params"]
        )

        self.assertIn(
            "std_test_f1", results.columns
        )
        self.assertIn(
            "std_test_accuracy", results.columns
        )
        self.assertIn(
            "std_test_balanced_accuracy", results.columns
        )
        self.assertIn(
            "split2_test_f1", results.columns
        )
        self.assertNotIn(
            "split3_test_f1", results.columns
        )

        expected = results.sort_values(
            [
                "mean_test_balanced_accuracy",
                "mean_test_accuracy",
                "candidate_id",
            ],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        assert_frame_equal(results, expected)

    def test_equal_scores_keep_original_candidate_order(self):
        _, results = tune_model(
            "naive_bayes",
            make_training_data(),
            n_splits=3,
            verbose=0,
            param_grid={
                "model__var_smoothing": [1e-9, 1e-9],
            },
        )

        self.assertEqual(
            results["candidate_id"].tolist(),
            [0, 1],
        )

    def test_preprocessing_is_fitted_only_inside_folds(self):
        train = make_training_data()

        pipeline = make_pipeline("naive_bayes")

        pipeline.set_params(
            prep__numeric__scale=RecordingScaler()
        )

        RecordingScaler.fitted_means.clear()

        with patch(
            "src.part_b.tuning.make_pipeline",
            return_value=pipeline,
        ):
            tune_model(
                "naive_bayes",
                train,
                n_splits=3,
                n_jobs=1,
                verbose=0,
                param_grid={
                    "model__var_smoothing": [
                        1e-9, 1e-7,
                    ],
                },
            )

        folds = expanding_cv(train, n_splits=3)

        expected = [
            train.iloc[ids]["return_0"].mean()
            for ids, _ in folds
        ] * 2

        # Two candidates times three folds, with no final refit.
        self.assertEqual(
            len(RecordingScaler.fitted_means),
            6,
        )

        np.testing.assert_allclose(
            sorted(RecordingScaler.fitted_means),
            sorted(expected),
        )

    def test_unavailable_training_outcomes_are_rejected(self):
        train = make_training_data()

        train["target_time"] = (
            train["target_time"]
            + pd.Timedelta(days=365)
        )

        with self.assertRaisesRegex(
            ValueError, "No training rows"
        ):
            tune_model(
                "naive_bayes",
                train,
                n_splits=3,
                verbose=0,
            )

    def test_invalid_model_or_parameter_fails(self):
        train = make_training_data()

        with self.assertRaises(ValueError):
            tune_model(
                "unknown",
                train,
                n_splits=3,
                verbose=0,
            )

        with self.assertRaises(ValueError):
            tune_model(
                "naive_bayes",
                train,
                n_splits=3,
                verbose=0,
                param_grid={
                    "model__does_not_exist": [1],
                },
            )

    def test_inner_holdout_tuning(self):
        train = make_training_data()
        original = train.copy(deep=True)

        params, results = tune_model(
            "naive_bayes",
            train,
            validation_fraction=0.20,
            n_jobs=1,
            verbose=0,
            param_grid={
                "model__var_smoothing": [
                    1e-9,
                    1e-7,
                ],
            },
        )

        self.assertEqual(len(results), 2)

        self.assertEqual(
            params,
            results.loc[0, "params"],
        )

        self.assertIn(
            "split0_test_f1",
            results.columns,
        )

        self.assertNotIn(
            "split1_test_f1",
            results.columns,
        )

        expected = results.sort_values(
            [
                "mean_test_balanced_accuracy",
                "mean_test_accuracy",
                "candidate_id",
            ],
            ascending=[False, False, True],
            kind="stable",
        ).reset_index(drop=True)

        assert_frame_equal(results, expected)
        assert_frame_equal(train, original)

    def test_inner_holdout_preprocessing_leakage(self):
        train = make_training_data()

        pipeline = make_pipeline("naive_bayes")

        pipeline.set_params(
            prep__numeric__scale=RecordingScaler()
        )

        RecordingScaler.fitted_means.clear()

        with patch(
            "src.part_b.tuning.make_pipeline",
            return_value=pipeline,
        ):
            tune_model(
                "naive_bayes",
                train,
                validation_fraction=0.20,
                n_jobs=1,
                verbose=0,
                param_grid={
                    "model__var_smoothing": [
                        1e-9,
                        1e-7,
                    ],
                },
            )

        train_ids, val_ids = inner_holdout(
            train,
            validation_fraction=0.20,
        )

        expected_mean = train.iloc[
            train_ids
        ]["return_0"].mean()

        self.assertEqual(
            len(RecordingScaler.fitted_means),
            2,
        )

        np.testing.assert_allclose(
            RecordingScaler.fitted_means,
            [expected_mean, expected_mean],
        )

    def test_invalid_validation_fraction(self):
        train = make_training_data()

        for fraction in (0, 1, -0.1, 1.1):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    tune_model(
                        "naive_bayes",
                        train,
                        validation_fraction=fraction,
                        verbose=0,
                    )
    def test_inner_holdout_unavailable_outcomes(self):
        train = make_training_data()

        train["target_time"] = (
            train["target_time"]
            + pd.Timedelta(days=365)
        )

        with self.assertRaisesRegex(
            ValueError, "No training rows"
        ):
            tune_model(
                "naive_bayes",
                train,
                validation_fraction=0.20,
                verbose=0,
            )