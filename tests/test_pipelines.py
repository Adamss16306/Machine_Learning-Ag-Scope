"""Checks for training-only preprocessing and model compatibility."""

import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from src.data_splitter import expanding_cv
from src.feature_engineering import NUMERIC, CATEGORICAL, FEATURES
from src.models import MODEL_NAMES, make_pipeline
from src.preprocessing import make_preprocessor


def make_features(count=48):
    steps = np.arange(count, dtype=float)

    data = pd.DataFrame({
        column: steps + position * 0.1
        for position, column in enumerate(NUMERIC)
    })

    data["hour"] = np.where(
        steps % 2 == 0, "0", "4"
    )

    data["day_of_week"] = np.where(
        steps % 3 == 0, "0", "1"
    )

    return data[FEATURES]


class TestPipelines(unittest.TestCase):
    def test_scaler_uses_training_rows_only(self):
        train = make_features(10)
        future = make_features(4)
        future[NUMERIC] = future[NUMERIC] + 10000

        prep = make_preprocessor(NUMERIC, CATEGORICAL)
        prep.fit(train)

        scaler = (
            prep.named_transformers_["numeric"]
            .named_steps["scale"]
        )

        self.assertAlmostEqual(scaler.mean_[0], 4.5)

        # Transforming future data must not update training statistics.
        prep.transform(future)

        self.assertAlmostEqual(scaler.mean_[0], 4.5)

    def test_imputation_uses_training_median(self):
        train = make_features(6)
        train.loc[0, "return_0"] = np.nan

        prep = make_preprocessor(NUMERIC, CATEGORICAL)
        prep.fit(train)

        numeric = prep.named_transformers_["numeric"]

        self.assertEqual(
            numeric.named_steps["impute"].statistics_[0],
            3.0,
        )

        future = make_features(1)
        future.loc[0, "return_0"] = np.nan

        transformed = prep.transform(future)

        recovered = (
            numeric.named_steps["scale"].inverse_transform(
                transformed[:, :len(NUMERIC)]
            )
        )

        self.assertAlmostEqual(recovered[0, 0], 3.0)

    def test_unknown_categories_are_supported(self):
        prep = make_preprocessor(NUMERIC, CATEGORICAL)
        train = prep.fit_transform(make_features())

        future = make_features(1)
        future[CATEGORICAL] = "unseen"

        transformed = prep.transform(future)

        self.assertEqual(
            transformed.shape[1], train.shape[1]
        )
        self.assertTrue(np.isfinite(transformed).all())

        self.assertTrue(
            (transformed[:, len(NUMERIC):] == 0).all()
        )

    def test_metadata_is_excluded(self):
        prep = make_preprocessor(NUMERIC, CATEGORICAL)
        data = make_features()

        expected = prep.fit_transform(data)

        data["label_1"] = 1
        data["target_time_1"] = "2030-01-01"

        actual = prep.transform(data)

        np.testing.assert_allclose(actual, expected)

    def test_each_model_can_fit_and_predict(self):
        data = make_features()
        y = np.arange(len(data)) % 2

        for name in MODEL_NAMES:
            with self.subTest(model=name):
                pipeline = make_pipeline(name)

                # Small ensembles keep this compatibility check quick.
                if name in ("random_forest", "xgboost"):
                    pipeline.set_params(
                        model__n_estimators=10
                    )

                pipeline.fit(data.iloc[:36], y[:36])

                predictions = pipeline.predict(
                    data.iloc[36:]
                )

                self.assertEqual(len(predictions), 12)

                self.assertTrue(
                    np.isin(predictions, [0, 1]).all()
                )

    def test_cross_validation_fits_separate_preprocessors(self):
        data = make_features()
        y = np.arange(len(data)) % 2

        times = pd.date_range(
            "2020-01-01",
            periods=len(data),
            freq="D",
            tz="UTC",
        )

        frame = pd.DataFrame({
            "decision_time": times,
            "target_time": times + pd.Timedelta(days=1),
            "y": y,
        })

        folds = expanding_cv(frame, n_splits=3)

        result = cross_validate(
            make_pipeline("decision_tree"),
            data,
            y,
            cv=folds,
            return_estimator=True,
            error_score="raise",
        )

        for estimator, (train_ids, _) in zip(
            result["estimator"], folds
        ):
            scaler = (
                estimator.named_steps["prep"]
                .named_transformers_["numeric"]
                .named_steps["scale"]
            )

            # Each fold must use its own training mean.
            self.assertAlmostEqual(
                scaler.mean_[0],
                data.iloc[train_ids]["return_0"].mean(),
            )

        self.assertIsNot(
            result["estimator"][0].named_steps["prep"],
            result["estimator"][1].named_steps["prep"],
        )

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            make_pipeline("unknown")