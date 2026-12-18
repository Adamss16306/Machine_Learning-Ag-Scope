import unittest

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.data_splitter import expanding_cv
from src.feature_engineering import FEATURES, NUMERIC
from src.models import make_pipeline
from src.visualization import (
    _block_order,
    builtin_importance,
    cv_block_importance,
    select_cv_winners,
)


class RecordingScaler(StandardScaler):
    seen = []

    def fit(self, X, y=None, sample_weight=None):
        self.seen.append(np.asarray(X)[:, 0].copy())
        return super().fit(
            X,
            y,
            sample_weight=sample_weight,
        )


def sample_train():
    steps = np.arange(180)

    frame = pd.DataFrame(
        0.0,
        index=steps,
        columns=NUMERIC,
    )

    frame["return_0"] = np.sin(steps)
    frame["hour"] = np.where(steps % 2, "4", "0")
    frame["day_of_week"] = "0"

    frame["decision_time"] = pd.date_range(
        "2020-01-01",
        periods=180,
        tz="UTC",
    )

    frame["target_time"] = (
        frame["decision_time"] + pd.Timedelta(days=1)
    )

    frame["y"] = (frame["return_0"] > 0).astype(int)

    return frame


class TestImportance(unittest.TestCase):
    def test_winners_use_cv_and_stable_ties(self):
        summary = pd.DataFrame({
            "horizon_days": [1, 1, 7, 7, 30, 30],
            "model": ["a", "b", "a", "b", "a", "b"],
            "model_order": [0, 1, 0, 1, 0, 1],
            "cv_mean_f1": [.6, .5, .6, .6, .6, .6],
            "cv_mean_accuracy": [.5, .9, .5, .7, .5, .5],
            "test_accuracy": [.1, .99, .99, .1, .1, .99],
        })

        winners = select_cv_winners(summary)

        self.assertEqual(
            winners["model"].tolist(),
            ["a", "b", "a"],
        )

    def test_native_importance_groups_one_hot_columns(self):
        frame = sample_train()
        frame[NUMERIC] = 0.0

        pipeline = make_pipeline("decision_tree")
        pipeline.fit(
            frame[FEATURES],
            (frame["hour"] == "0").astype(int),
        )

        before = joblib.hash(pipeline)
        table, encoded = builtin_importance(pipeline)

        self.assertEqual(set(table["feature"]), set(FEATURES))
        self.assertAlmostEqual(table["importance_mean"].sum(), 1.0)

        self.assertAlmostEqual(
            table.set_index("feature").loc[
                "hour", "importance_mean"
            ],
            1.0,
        )

        self.assertEqual(
            (encoded["feature"] == "hour").sum(),
            2,
        )

        self.assertEqual(joblib.hash(pipeline), before)

    def test_blocks_preserve_internal_order(self):
        order = _block_order(
            23,
            5,
            np.random.default_rng(42),
        )

        np.testing.assert_array_equal(
            np.sort(order),
            np.arange(23),
        )

        self.assertFalse(
            np.array_equal(order, np.arange(23))
        )

        positions = np.argsort(order)

        for start in range(0, 23, 5):
            np.testing.assert_array_equal(
                np.diff(positions[start:start + 5]),
                1,
            )

    def test_cv_fits_only_fold_training_and_preserves_pipeline(self):
        frame = sample_train()

        pipeline = make_pipeline("svm")
        pipeline.set_params(
            prep__numeric__scale=RecordingScaler()
        )
        pipeline.fit(frame[FEATURES], frame["y"])

        before = joblib.hash(pipeline)
        RecordingScaler.seen.clear()

        table, details, folds = cv_block_importance(
            pipeline,
            frame,
            n_splits=3,
            n_repeats=2,
            verbose=False,
        )

        self.assertEqual(len(RecordingScaler.seen), 3)

        for seen, (tr, va) in zip(
            RecordingScaler.seen,
            expanding_cv(frame, 3),
        ):
            np.testing.assert_array_equal(
                seen,
                frame.iloc[tr]["return_0"],
            )

            self.assertLess(
                frame.iloc[tr]["target_time"].max(),
                frame.iloc[va]["decision_time"].min(),
            )

        self.assertEqual(joblib.hash(pipeline), before)

        self.assertEqual(
            (len(table), len(details), len(folds)),
            (18, 108, 3),
        )

        self.assertTrue((table["n_scores"] == 6).all())

        by_feature = table.set_index("feature")

        self.assertGreater(
            by_feature.loc["return_0", "importance_mean"],
            0,
        )

        self.assertEqual(
            by_feature.loc["volatility_36", "importance_mean"],
            0,
        )

    def test_permutation_is_repeatable(self):
        frame = sample_train()
        pipeline = make_pipeline("svm")

        first = cv_block_importance(
            pipeline,
            frame,
            n_splits=2,
            n_repeats=1,
            verbose=False,
        )

        second = cv_block_importance(
            pipeline,
            frame,
            n_splits=2,
            n_repeats=1,
            verbose=False,
        )

        for left, right in zip(first, second):
            pd.testing.assert_frame_equal(left, right)

    def test_invalid_parameters_and_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            _block_order(10, 0, np.random.default_rng(42))

        with self.assertRaises(ValueError):
            _block_order(10, 10, np.random.default_rng(42))

        with self.assertRaises(ValueError):
            cv_block_importance(
                make_pipeline("svm"),
                sample_train(),
                n_repeats=0,
            )

        with self.assertRaises(ValueError):
            select_cv_winners(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()