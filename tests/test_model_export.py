import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import NotFittedError

from src.feature_engineering import FEATURES, NUMERIC
from src.models import make_pipeline
from src.model_export import (
    export_pipeline,
    load_model,
    predict_model,
)


class TestModelExport(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.path = Path(self.temp.name) / "model.joblib"

        rng = np.random.default_rng(42)

        self.data = pd.DataFrame(
            rng.normal(size=(80, len(NUMERIC))),
            columns=NUMERIC,
        )

        self.data["hour"] = np.where(
            np.arange(80) % 2, "0", "4"
        )
        self.data["day_of_week"] = "1"
        self.y = (self.data["return_0"] > 0).astype(int)

    def checkpoint(self, name="decision_tree"):
        pipeline = make_pipeline(name)
        pipeline.fit(self.data[FEATURES], self.y)

        return {
            "pipeline": pipeline,
            "features": list(FEATURES),
            "model_name": name,
            "horizon_days": 1,
            "signature": "test-signature",
        }

    def metadata(self, checkpoint):
        return {
            key: checkpoint[key]
            for key in (
                "model_name",
                "horizon_days",
                "signature",
            )
        }

    def test_all_five_models_round_trip_without_training(self):
        for name in (
            "naive_bayes",
            "decision_tree",
            "random_forest",
            "xgboost",
            "svm",
        ):
            with self.subTest(model=name):
                checkpoint = self.checkpoint(name)
                before = joblib.hash(checkpoint["pipeline"])

                with patch.object(
                    type(checkpoint["pipeline"]),
                    "fit",
                    side_effect=AssertionError(
                        "Export must not train"
                    ),
                ):
                    record = export_pipeline(
                        checkpoint,
                        self.path,
                        self.data.iloc[:12],
                        self.metadata(checkpoint),
                    )

                    loaded = load_model(self.path)
                    result = predict_model(
                        loaded,
                        self.data.iloc[:12],
                    )

                self.assertEqual(
                    record["bytes"],
                    self.path.stat().st_size,
                )
                self.assertEqual(
                    record["verification_rows"], 12
                )
                self.assertEqual(
                    len(record["sha256"]), 64
                )
                self.assertEqual(
                    joblib.hash(checkpoint["pipeline"]),
                    before,
                )

                expected = (
                    "decision_function"
                    if name == "svm"
                    else "probability"
                )

                self.assertTrue(
                    result["score_type"].eq(expected).all()
                )

    def test_metadata_importance_and_input_selection_are_preserved(self):
        checkpoint = self.checkpoint()

        metadata = {
            **self.metadata(checkpoint),
            "test_metrics": {"f1": .6},
        }

        importance = [{
            "feature": "return_0",
            "importance_mean": 1.0,
        }]

        export_pipeline(
            checkpoint,
            self.path,
            self.data,
            metadata,
            importance,
        )

        loaded = load_model(self.path)

        self.assertEqual(loaded["metadata"], metadata)
        self.assertEqual(
            loaded["feature_importance"],
            importance,
        )

        changed = self.data[FEATURES[::-1]].copy()
        changed["label_1"] = 1

        pd.testing.assert_frame_equal(
            predict_model(loaded, self.data),
            predict_model(loaded, changed),
        )

    def test_invalid_inputs_and_schema_are_rejected(self):
        checkpoint = self.checkpoint()

        export_pipeline(
            checkpoint,
            self.path,
            self.data,
            self.metadata(checkpoint),
        )

        loaded = load_model(self.path)

        with self.assertRaises(ValueError):
            predict_model(
                loaded,
                self.data.drop(columns="return_0"),
            )

        with self.assertRaises(ValueError):
            predict_model(loaded, self.data.iloc[:0])

        loaded["features"] = FEATURES[::-1]
        joblib.dump(loaded, self.path)

        with self.assertRaises(ValueError):
            load_model(self.path)

    def test_unfitted_pipeline_and_wrong_metadata_are_rejected(self):
        checkpoint = self.checkpoint()

        wrong = {
            **self.metadata(checkpoint),
            "horizon_days": 7,
        }

        with self.assertRaises(ValueError):
            export_pipeline(
                checkpoint,
                self.path,
                self.data,
                wrong,
            )

        checkpoint["pipeline"] = make_pipeline(
            "decision_tree"
        )

        with self.assertRaises(NotFittedError):
            export_pipeline(
                checkpoint,
                self.path,
                self.data,
                self.metadata(checkpoint),
            )

        self.assertFalse(self.path.exists())

    def test_failed_save_preserves_previous_export(self):
        checkpoint = self.checkpoint()
        metadata = self.metadata(checkpoint)

        export_pipeline(
            checkpoint,
            self.path,
            self.data,
            metadata,
        )

        original = self.path.read_bytes()

        with patch(
            "src.model_export.joblib.dump",
            side_effect=OSError("Disk full"),
        ):
            with self.assertRaises(OSError):
                export_pipeline(
                    checkpoint,
                    self.path,
                    self.data,
                    metadata,
                )

        self.assertEqual(
            self.path.read_bytes(),
            original,
        )
        self.assertEqual(
            list(self.path.parent.glob("*.tmp")),
            [],
        )

    def test_changed_predictions_prevent_publishing(self):
        checkpoint = self.checkpoint()

        export_pipeline(
            checkpoint,
            self.path,
            self.data,
            self.metadata(checkpoint),
        )

        corrupted = load_model(self.path)

        corrupted["pipeline"] = make_pipeline(
            "decision_tree"
        )
        corrupted["pipeline"].fit(
            self.data[FEATURES],
            1 - self.y,
        )

        original = self.path.read_bytes()

        with patch(
            "src.model_export.load_model",
            return_value=corrupted,
        ):
            with self.assertRaises(ValueError):
                export_pipeline(
                    checkpoint,
                    self.path,
                    self.data,
                    self.metadata(checkpoint),
                )

        self.assertEqual(
            self.path.read_bytes(),
            original,
        )


if __name__ == "__main__":
    unittest.main()