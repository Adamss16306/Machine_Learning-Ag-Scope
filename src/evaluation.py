"""Prediction tables, binary metrics, and past-only baseline signals."""

from numbers import Integral

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.feature_engineering import FEATURES


BASELINES = (
    "always_up",
    "train_majority",
    "previous_period",
)


def _binary(values, name):
    array = np.asarray(values)

    if array.ndim != 1 or len(array) == 0:
        raise ValueError(
            f"{name} must be a nonempty one-dimensional array."
        )

    series = pd.Series(array)

    if series.isna().any() or not series.isin([0, 1]).all():
        raise ValueError(
            f"{name} must contain known binary labels."
        )

    return series.to_numpy(dtype=int)


def _scores(values, length):
    array = np.asarray(values, dtype=float)

    if (
        array.ndim != 1
        or len(array) != length
        or not np.isfinite(array).all()
    ):
        raise ValueError(
            "Scores must be finite and match the prediction rows."
        )

    return array


def prediction_frame(
    frame, predicted, scores, model, horizon, score_type
):
    """Store predictions, true outcomes, and their timing."""

    truth = _binary(frame["y"], "y")
    predicted = _binary(predicted, "predicted")

    if len(predicted) != len(truth):
        raise ValueError(
            "Prediction count does not match the input rows."
        )

    scores = _scores(scores, len(truth))

    result = frame[
        ["decision_time", "target_time", "y"]
    ].copy()

    result = result.reset_index(drop=True).rename(
        columns={"y": "y_true"}
    )

    result["y_true"] = truth
    result["y_pred"] = predicted
    result["score"] = scores
    result["score_type"] = score_type
    result["model"] = model
    result["horizon_days"] = horizon

    return result


def model_predictions(bundle, test):
    """Predict with a fitted checkpoint without fitting anything."""

    if list(bundle["features"]) != list(FEATURES):
        raise ValueError(
            "Checkpoint predictors do not match the project feature list."
        )

    pipeline = bundle["pipeline"]

    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError(
            "The model must be fitted on binary labels 0 and 1."
        )

    X = test[FEATURES]
    predicted = pipeline.predict(X)

    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X)
        score_type = "decision_function"
    else:
        scores = pipeline.predict_proba(X)[:, 1]
        score_type = "probability"

    return prediction_frame(
        test,
        predicted,
        scores,
        bundle["model_name"],
        bundle["horizon_days"],
        score_type,
    )


def evaluate_predictions(predictions):
    """Calculate metrics for one model/horizon prediction table."""

    truth = _binary(
        predictions["y_true"], "y_true"
    )
    predicted = _binary(
        predictions["y_pred"], "y_pred"
    )

    if len(truth) != len(predicted):
        raise ValueError(
            "True and predicted label counts do not match."
        )

    scores = _scores(predictions["score"], len(truth))
    both_classes = len(np.unique(truth)) == 2

    tn, fp, fn, tp = confusion_matrix(
        truth,
        predicted,
        labels=[0, 1],
    ).ravel()

    return {
        "n_rows": len(truth),
        "n_up": int(truth.sum()),
        "accuracy": float(
            accuracy_score(truth, predicted)
        ),
        "precision": float(
            precision_score(
                truth, predicted, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                truth, predicted, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                truth, predicted, zero_division=0
            )
        ),
        "balanced_accuracy": (
            float(balanced_accuracy_score(truth, predicted))
            if both_classes else np.nan
        ),
        "roc_auc": (
            float(roc_auc_score(truth, scores))
            if both_classes else np.nan
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def baseline_predictions(train, test, history, horizon):
    """Build baseline signals without using test outcomes."""

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError(
            "horizon must be a positive integer number of days."
        )

    train_y = _binary(
        train["y"], "training labels"
    )

    # Resolve a training-majority tie in favor of UP.
    majority = int(train_y.sum() * 2 >= len(train_y))

    dates = pd.DatetimeIndex(
        pd.to_datetime(
            history["decision_time"], utc=True
        )
    )

    if (
        dates.hasnans
        or not dates.is_monotonic_increasing
        or not dates.is_unique
    ):
        raise ValueError(
            "Historical decision times must be present, sorted, and unique."
        )

    past_close = pd.to_numeric(
        history["close"], errors="raise"
    ).to_numpy(dtype=float)

    current_close = pd.to_numeric(
        test["close"], errors="raise"
    ).to_numpy(dtype=float)

    for prices in (past_close, current_close):
        if (
            not np.isfinite(prices).all()
            or (prices <= 0).any()
        ):
            raise ValueError(
                "Baseline prices must be finite and positive."
            )

    # Look backward by the horizon from each current decision time.
    requested = pd.DatetimeIndex(
        pd.to_datetime(
            test["decision_time"], utc=True
        )
    ) - pd.Timedelta(days=int(horizon))

    # Choose the last historical close at or before that past time.
    positions = dates.searchsorted(
        requested, side="right"
    ) - 1

    available = positions >= 0

    # Fall back to training majority when history is insufficient.
    previous = np.full(
        len(test), majority, dtype=int
    )

    previous[available] = (
        current_close[available]
        > past_close[positions[available]]
    ).astype(int)

    signals = {
        "always_up": np.ones(
            len(test), dtype=int
        ),
        "train_majority": np.full(
            len(test), majority, dtype=int
        ),
        "previous_period": previous,
    }

    return pd.concat(
        [
            prediction_frame(
                test,
                labels,
                labels.astype(float),
                name,
                horizon,
                "binary_signal",
            )
            for name, labels in signals.items()
        ],
        ignore_index=True,
    )