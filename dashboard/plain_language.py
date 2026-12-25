"""Plain-language labels and read-only summaries for public dashboard views."""

import pandas as pd

METHOD_LABELS = {
    "decision_tree": "Rule-based forecast",
    "naive_bayes": "Probability-based forecast",
    "random_forest": "Multiple decision trees",
    "xgboost": "Boosted decision trees",
    "svm": "Pattern separation",
}

METHOD_DETAILS = {
    "decision_tree": "Decision Tree: makes a decision using a set of learned rules.",
    "naive_bayes": "Naive Bayes: combines statistical evidence from price indicators.",
    "random_forest": "Random Forest: combines decisions from many trees.",
    "xgboost": "XGBoost: combines trees that learn to correct earlier errors.",
    "svm": "Support Vector Machine (SVM): separates learned patterns into two directions.",
}

METRICS = {
    "balanced_accuracy": ("Fair success rate", "Average of the success rates for actual rises and actual falls or unchanged prices. Both directions count equally; 50% is the no-skill reference."),
    "accuracy": ("Overall success rate", "Percentage of all historical direction predictions that were correct. This can be high if one direction occurs more often."),
    "precision": ("Correct rise alerts", "Of predictions of a rise, the fraction that actually rose."),
    "recall": ("Rises detected", "Of all actual rises, the fraction correctly predicted as rises."),
    "f1": ("Rise detection balance (F1)", "Combines correct rise alerts and rises detected into one score. It does not describe overall accuracy."),
    "roc_auc": ("Direction separation (ROC AUC)", "How well prediction scores rank actual rises above falls or unchanged prices, across possible thresholds. 50% is the no-skill reference."),
}

BASELINE_LABELS = {
    "always_up": "Always predict a rise",
    "previous_period": "Repeat the previous direction",
    "train_majority": "Predict the more common training direction",
}


def method_label(value):
    return METHOD_LABELS.get(value, str(value))


def horizon_label(days):
    return f"{days} day ahead" if days == 1 else f"{days} days ahead"


def historical_comparison(pooled, comparison, horizon):
    """Compare each method with its strongest matched baseline on fair success."""
    current = pooled.loc[pooled["horizon_days"].eq(horizon)].copy()
    references = comparison.loc[comparison["horizon_days"].eq(horizon)].copy()
    references = references.sort_values("baseline_ba", ascending=False, kind="stable")
    references = references.drop_duplicates("candidate_id")
    current = current.merge(
        references[["candidate_id", "baseline", "baseline_ba"]],
        on="candidate_id", how="left", validate="one_to_one",
    )
    current["method"] = current["model"].map(method_label)
    current["baseline_name"] = current["baseline"].map(BASELINE_LABELS)
    current["difference_pp"] = 100 * (current["balanced_accuracy"] - current["baseline_ba"])
    return current.sort_values("balanced_accuracy", ascending=False, kind="stable")


def forecast_description(result):
    direction = "Rise" if int(result["prediction"]) == 1 else "Fall or stay unchanged"
    if result["score_type"] == "probability":
        return direction, f'{float(result["score"]):.1%}'
    # A decision score is not a probability or calibrated confidence.
    return direction, None


def automatic_method(selected, horizon):
    """Use only pre-evaluation validation scores to choose the default method."""
    options = selected.loc[selected["horizon_days"].eq(horizon)]
    ordered = options.sort_values(
        ["best_cv_ba", "best_cv_auc", "model"],
        ascending=[False, False, True], kind="stable",
    )
    return ordered.iloc[0]["model"]


def overall_accuracy(pooled):
    """Prediction-weighted overall accuracy across all published configurations."""
    return float((pooled["tn"].sum() + pooled["tp"].sum()) / pooled["n_rows"].sum())
