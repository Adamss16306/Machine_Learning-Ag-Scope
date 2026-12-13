"""Checks for metrics, baseline timing, scores, and plot export."""

import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal

from src.evaluation import (
    prediction_frame,
    model_predictions,
    evaluate_predictions,
    baseline_predictions,
)
from src.feature_engineering import NUMERIC, FEATURES
from src.visualization import save_evaluation_plots


def make_frame(labels):
    steps = np.arange(len(labels), dtype=float)

    frame = pd.DataFrame({
        column: steps + i
        for i, column in enumerate(NUMERIC)
    })

    frame["hour"] = "4"
    frame["day_of_week"] = "0"

    times = pd.date_range(
        "2026-01-01 04:00",
        periods=len(labels),
        freq="D",
        tz="UTC",
    )

    frame["decision_time"] = times
    frame["target_time"] = (
        times + pd.Timedelta(days=1)
    )
    frame["close"] = 10 + steps
    frame["y"] = labels

    return frame


class MarginModel:
    classes_ = np.array([0, 1])

    def predict(self, X):
        if list(X.columns) != FEATURES:
            raise AssertionError("Unexpected predictors")

        return np.ones(len(X), dtype=int)

    def decision_function(self, X):
        return np.linspace(-1, 1, len(X))


class ProbabilityModel:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile(
            [0.8, 0.2], (len(X), 1)
        )


class TestEvaluation(unittest.TestCase):
    def test_known_metric_values(self):
        predictions = prediction_frame(
            make_frame([0, 0, 1, 1]),
            [0, 1, 0, 1],
            [0.1, 0.8, 0.2, 0.9],
            "example",
            1,
            "probability",
        )

        metrics = evaluate_predictions(predictions)

        for name in (
            "accuracy", "precision", "recall",
            "f1", "balanced_accuracy",
        ):
            self.assertAlmostEqual(
                metrics[name], 0.5
            )

        self.assertAlmostEqual(
            metrics["roc_auc"], 0.75
        )

        for name in ("tn", "fp", "fn", "tp"):
            self.assertEqual(metrics[name], 1)

    def test_single_actual_class_has_no_auc(self):
        predictions = prediction_frame(
            make_frame([0, 0, 0, 0]),
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            "example",
            1,
            "binary_signal",
        )

        metrics = evaluate_predictions(predictions)

        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["f1"], 0)
        self.assertTrue(np.isnan(metrics["roc_auc"]))
        self.assertTrue(
            np.isnan(metrics["balanced_accuracy"])
        )

    def test_invalid_predictions_are_rejected(self):
        cases = (
            ([0, 1], [0, 1]),
            ([0, 1, 2, 0], [0] * 4),
            ([0] * 4, [np.nan] * 4),
        )

        for labels, scores in cases:
            with self.subTest(
                labels=labels, scores=scores
            ):
                with self.assertRaises(ValueError):
                    prediction_frame(
                        make_frame([0, 0, 1, 1]),
                        labels,
                        scores,
                        "example",
                        1,
                        "score",
                    )

    def test_model_score_types(self):
        test = make_frame([0, 0, 1, 1])

        cases = (
            (MarginModel(), "decision_function"),
            (ProbabilityModel(), "probability"),
        )

        for model, kind in cases:
            with self.subTest(kind=kind):
                bundle = {
                    "features": FEATURES,
                    "pipeline": model,
                    "model_name": "example",
                    "horizon_days": 1,
                }

                result = model_predictions(
                    bundle, test
                )

                self.assertTrue(
                    result["score_type"].eq(kind).all()
                )

                if kind == "probability":
                    np.testing.assert_allclose(
                        result["score"], 0.2
                    )
                else:
                    np.testing.assert_allclose(
                        result["score"],
                        np.linspace(-1, 1, 4),
                    )

    def test_baseline_directions(self):
        history = make_frame([0, 1, 0, 1])
        history["close"] = [10, 12, 11, 11]

        result = baseline_predictions(
            make_frame([0, 0, 1]),
            history.iloc[1:],
            history,
            1,
        )

        expected = {
            "always_up": [1, 1, 1],
            "train_majority": [0, 0, 0],
            "previous_period": [1, 0, 0],
        }

        for name, labels in expected.items():
            actual = result.loc[
                result["model"].eq(name), "y_pred"
            ]

            self.assertEqual(
                actual.tolist(), labels
            )

    def test_missing_history_uses_training_majority_and_tie_is_up(self):
        history = make_frame([0, 1, 0, 1])
        history["close"] = [10, 9, 11, 13]

        result = baseline_predictions(
            make_frame([0, 1]),
            history.iloc[:2],
            history,
            1,
        )

        previous = result.loc[
            result["model"].eq("previous_period"),
            "y_pred",
        ]

        self.assertEqual(
            previous.tolist(), [1, 0]
        )

    def test_future_history_does_not_change_baselines(self):
        history = make_frame([0, 1, 0, 1, 0, 1])
        train = make_frame([0, 0, 1])
        test = history.iloc[1:4].copy()

        expected = baseline_predictions(
            train, test, history, 1
        )

        changed = history.copy(deep=True)
        changed.loc[4:, "close"] *= 100

        actual = baseline_predictions(
            train, test, changed, 1
        )

        assert_frame_equal(actual, expected)

    def test_test_outcomes_do_not_change_baseline_signals(self):
        history = make_frame([0, 1, 0, 1, 0, 1])
        train = make_frame([0, 0, 1])
        test = history.iloc[1:4].copy()

        expected = baseline_predictions(
            train, test, history, 1
        )

        changed = test.copy(deep=True)
        changed["y"] = 1 - changed["y"]

        actual = baseline_predictions(
            train, changed, history, 1
        )

        assert_frame_equal(
            actual.drop(columns="y_true"),
            expected.drop(columns="y_true"),
        )

    def test_plot_files_are_created(self):
        for labels in (
            [0, 1, 0, 1],
            [0, 0, 0, 0],
        ):
            with self.subTest(labels=labels):
                frame = make_frame(labels)

                predictions = baseline_predictions(
                    make_frame([0, 1]),
                    frame,
                    frame,
                    1,
                )

                with tempfile.TemporaryDirectory() as folder:
                    paths = save_evaluation_plots(
                        predictions, folder
                    )

                    self.assertEqual(
                        {p.name for p in paths},
                        {
                            "confusion_1d.png",
                            "roc_1d.png",
                        },
                    )

                    for path in paths:
                        self.assertGreater(
                            path.stat().st_size, 0
                        )

                        self.assertEqual(
                            path.read_bytes()[:8],
                            b"\x89PNG\r\n\x1a\n",
                        )