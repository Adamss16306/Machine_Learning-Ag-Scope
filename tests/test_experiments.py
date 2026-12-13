"""Integration checks for Part A ordering, exports, and resume."""

import io
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.evaluation import model_predictions
from src.experiments import run_part_a
from src.feature_engineering import build_features
from src.models import MODEL_NAMES
from src.target_engineering import add_targets
from src.training import train_and_checkpoint


def make_dataset(path):
    steps = np.arange(600, dtype=float)

    close = (
        30 + np.sin(steps)
        + 0.1 * np.cos(steps / 20)
    )

    bars = pd.DataFrame({
        "timestamp": pd.date_range(
            "2015-01-01",
            periods=600,
            freq="D",
            tz="UTC",
        ),
        "open": close,
        "high": close + 0.2,
        "low": close - 0.2,
        "close": close,
        "volume": 100 + steps % 50,
    })

    result = add_targets(build_features(bars))
    result.to_csv(path, index=False)


def make_config():
    return {
        "project": {"random_state": 42},
        "models": list(MODEL_NAMES),
        "targets": {"horizons": [1, 7, 30]},
        "part_a": {
            "train_fraction": 0.70,
            "cv_folds": 5,
            "n_jobs": 1,
        },
    }


def small_training(
    name, train, horizon, checkpoint_dir, **kwargs
):
    # Keep the real pipelines and five folds, with a small test grid.
    if name in ("random_forest", "xgboost"):
        grid = {"model__n_estimators": [2]}
    else:
        grid = {}

    kwargs["verbose"] = 0

    return train_and_checkpoint(
        name,
        train,
        horizon,
        checkpoint_dir,
        param_grid=grid,
        **kwargs,
    )


class TestExperiments(unittest.TestCase):
    def test_full_run_exports_and_reuses_final_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "features.csv"
            output = root / "results"

            make_dataset(source)

            with patch(
                "src.experiments.train_and_checkpoint",
                side_effect=small_training,
            ) as trainer:

                def checked_prediction(bundle, test):
                    self.assertEqual(
                        trainer.call_count, 15
                    )

                    self.assertTrue(
                        list(output.glob(
                            "*/selected_by_cv.csv"
                        ))
                    )

                    return model_predictions(bundle, test)

                with patch(
                    "src.experiments.model_predictions",
                    side_effect=checked_prediction,
                ):
                    with redirect_stdout(io.StringIO()):
                        first = run_part_a(
                            make_config(), source, output
                        )

                self.assertFalse(
                    first["reused_predictions"]
                )
                self.assertEqual(
                    len(first["metrics"]), 24
                )
                self.assertEqual(
                    len(first["selected_by_cv"]), 3
                )
                self.assertEqual(
                    first["metrics"]["selected_by_cv"].sum(),
                    3,
                )

                report = first["output_dir"]

                for filename in (
                    "comparison.csv",
                    "test_metrics.csv",
                    "test_predictions.csv",
                    "confusion_matrices.csv",
                    "cv_summary.csv",
                    "cv_results.csv",
                    "selected_by_cv.csv",
                    "splits.csv",
                    "cv_folds.csv",
                    "manifest.json",
                ):
                    self.assertTrue(
                        (report / filename).exists(),
                        filename,
                    )

                self.assertEqual(
                    len(list(
                        (report / "plots").glob("*.png")
                    )),
                    6,
                )

                # A repeated run must reuse training and final predictions.
                with patch(
                    "src.training.tune_model",
                    side_effect=AssertionError("Retuned"),
                ):
                    with patch(
                        "src.experiments.model_predictions",
                        side_effect=AssertionError(
                            "Predicted again"
                        ),
                    ):
                        with redirect_stdout(io.StringIO()):
                            second = run_part_a(
                                make_config(), source, output
                            )

                self.assertTrue(
                    second["reused_predictions"]
                )
                self.assertEqual(
                    first["output_dir"],
                    second["output_dir"],
                )

    def test_training_failure_prevents_test_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "features.csv"
            output = root / "results"

            make_dataset(source)

            def interrupted(name, *args, **kwargs):
                if name == "xgboost":
                    raise RuntimeError(
                        "Simulated interruption"
                    )

                return small_training(
                    name, *args, **kwargs
                )

            with patch(
                "src.experiments.train_and_checkpoint",
                side_effect=interrupted,
            ):
                with patch(
                    "src.experiments.model_predictions"
                ) as predictor:
                    with self.assertRaisesRegex(
                        RuntimeError, "Simulated"
                    ):
                        with redirect_stdout(io.StringIO()):
                            run_part_a(
                                make_config(), source, output
                            )

                    predictor.assert_not_called()

            self.assertEqual(
                len(list(
                    (output / "checkpoints").glob("*.joblib")
                )),
                3,
            )

            self.assertFalse(
                (output / "evaluations").exists()
            )

    def test_incomplete_model_list_is_rejected(self):
        config = make_config()
        config["models"] = ["naive_bayes"]

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(
                ValueError, "five"
            ):
                run_part_a(
                    config,
                    Path(folder) / "unused.csv",
                    Path(folder) / "results",
                )

    def test_main_dispatches_part_a_without_loading_raw_data(self):
        import main as cli

        config = make_config()

        config["data"] = {
            "features_path": "data/processed/features.csv"
        }

        config["part_a"]["results_path"] = (
            "results/summary/part_a"
        )

        with patch(
            "sys.argv", ["main.py", "part-a"]
        ):
            with patch(
                "main.load_config",
                return_value=config,
            ):
                with patch(
                    "main.load_data",
                    side_effect=AssertionError(
                        "Loaded raw data"
                    ),
                ):
                    with patch(
                        "src.experiments.run_part_a"
                    ) as run:
                        cli.main()

        run.assert_called_once_with(
            config,
            cli.ROOT / "data/processed/features.csv",
            cli.ROOT / "results/summary/part_a",
        )