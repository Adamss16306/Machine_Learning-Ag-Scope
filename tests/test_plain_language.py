"""Regression tests for the plain-language presentation layer."""

import unittest

import pandas as pd

from dashboard.plain_language import (
    forecast_description, historical_comparison, method_label, horizon_label,
    automatic_method, overall_accuracy,
)


class PlainLanguageTests(unittest.TestCase):
    def test_forecast_uses_actual_score_type(self):
        self.assertEqual(
            forecast_description({"prediction": 1, "score": .72, "score_type": "probability"}),
            ("Rise", "72.0%"),
        )
        self.assertEqual(
            forecast_description({"prediction": 0, "score": -2.3, "score_type": "decision_function"}),
            ("Fall or stay unchanged", None),
        )

    def test_strongest_matching_baseline_and_percentage_points(self):
        pooled = pd.DataFrame([
            {"candidate_id": "a", "horizon_days": 1, "model": "svm", "balanced_accuracy": .52, "accuracy": .59},
            {"candidate_id": "b", "horizon_days": 1, "model": "random_forest", "balanced_accuracy": .48, "accuracy": .61},
        ])
        comparison = pd.DataFrame([
            {"candidate_id": "a", "horizon_days": 1, "baseline": "always_up", "baseline_ba": .50},
            {"candidate_id": "a", "horizon_days": 1, "baseline": "previous_period", "baseline_ba": .54},
            {"candidate_id": "b", "horizon_days": 1, "baseline": "always_up", "baseline_ba": .50},
            {"candidate_id": "a", "horizon_days": 7, "baseline": "always_up", "baseline_ba": .90},
        ])
        result = historical_comparison(pooled, comparison, 1)
        self.assertEqual(result["candidate_id"].tolist(), ["a", "b"])
        self.assertEqual(result["baseline"].tolist(), ["previous_period", "always_up"])
        self.assertAlmostEqual(result.iloc[0]["difference_pp"], -2)
        self.assertAlmostEqual(result.iloc[1]["difference_pp"], -2)
        self.assertEqual(result.iloc[0]["accuracy"], .59)

    def test_automatic_uses_earlier_validation_only(self):
        selected = pd.DataFrame([
            {"horizon_days": 1, "model": "svm", "best_cv_ba": .53, "best_cv_auc": .51},
            {"horizon_days": 1, "model": "naive_bayes", "best_cv_ba": .51, "best_cv_auc": .54},
            {"horizon_days": 7, "model": "random_forest", "best_cv_ba": .59, "best_cv_auc": .60},
        ])
        self.assertEqual(automatic_method(selected, 1), "svm")

    def test_overall_accuracy_is_prediction_weighted(self):
        pooled = pd.DataFrame([
            {"tn": 2, "tp": 3, "n_rows": 10},
            {"tn": 3, "tp": 6, "n_rows": 20},
        ])
        self.assertAlmostEqual(overall_accuracy(pooled), 14 / 30)

    def test_friendly_labels_keep_meaning(self):
        self.assertEqual(method_label("random_forest"), "Multiple decision trees")
        self.assertEqual(horizon_label(1), "1 day ahead")
        self.assertEqual(horizon_label(7), "7 days ahead")


def test_forecast_view_with_saved_models():
    from streamlit.testing.v1 import AppTest
    from dashboard import ROOT

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    assert any(h.value == "Will silver go up or down?" for h in app.header)
    next(b for b in app.button if b.label == "Generate forecast").click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Expected direction" for m in app.metric)


def test_reliability_view_explains_30_day_result():
    from streamlit.testing.v1 import AppTest
    from dashboard import ROOT

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.sidebar.radio[0].set_value("Further Evaluation").run()
    assert not app.exception and not app.error
    next(s for s in app.selectbox if s.label == "Which forecast period?").set_value(30).run()
    assert not app.exception and not app.error
    assert any("did not beat" in warning.value for warning in app.warning)
    assert any(m.label == "Best historical result" and m.value == "49.9%" for m in app.metric)


if __name__ == "__main__":
    unittest.main()
