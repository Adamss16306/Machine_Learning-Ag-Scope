"""Chronological splitting with purging based on label outcome times."""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def _check_frame(frame):
    """Validate the prepared data before splitting."""

    required = {"decision_time", "target_time", "y"}

    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(
            "Expected a nonempty prepared horizon frame."
        )

    for column in ("decision_time", "target_time"):
        if not isinstance(frame[column].dtype, pd.DatetimeTZDtype):
            raise ValueError(
                f"{column} must contain timezone-aware datetimes."
            )

        if frame[column].isna().any():
            raise ValueError(
                f"{column} contains missing times."
            )

    times = frame["decision_time"]

    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError(
            "Decision times must be sorted and unique."
        )

    if not frame["y"].isin([0, 1]).all():
        raise ValueError(
            "Labels must be known binary values: 0 or 1."
        )

    if not frame["target_time"].gt(times).all():
        raise ValueError(
            "Each target outcome must occur after its decision time."
        )


def horizon_frame(data, horizon):
    """Keep known outcomes for one horizon and add common column names."""

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError(
            "horizon must be a positive integer number of days."
        )

    label = f"label_{horizon}"
    target = f"target_time_{horizon}"

    missing = {"decision_time", label, target} - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Known labels must have known outcome times, and vice versa.
    known = data[label].notna()

    if not known.equals(data[target].notna()):
        raise ValueError(
            "Label and target-time availability do not match."
        )

    # Filter this horizon only; other horizons may have different unknown rows.
    frame = data.loc[known].copy()

    frame["decision_time"] = pd.to_datetime(
        frame["decision_time"], utc=True
    )

    frame["target_time"] = pd.to_datetime(
        frame[target], utc=True
    )

    frame["y"] = pd.to_numeric(
        frame[label], errors="raise"
    )

    _check_frame(frame)

    frame["y"] = frame["y"].astype(int)

    return frame.reset_index(drop=True)


def _purged_train(frame, candidates, boundary):
    """Keep training rows whose outcomes were known before the boundary."""

    keep = (
        frame.iloc[candidates]["target_time"]
        .lt(boundary)
        .to_numpy()
    )

    retained = candidates[keep]

    if not len(retained):
        raise ValueError(
            "No training rows remain after purging."
        )

    if frame.iloc[retained]["y"].nunique() != 2:
        raise ValueError(
            "Training needs both classes after purging."
        )

    return retained


def chronological_split(frame, train_fraction=0.70):
    """Return purged training data, test data, and split metadata."""

    _check_frame(frame)

    if not 0 < train_fraction < 1:
        raise ValueError(
            "train_fraction must be between 0 and 1."
        )

    split = int(len(frame) * train_fraction)

    if not 0 < split < len(frame):
        raise ValueError(
            "Too few rows for the requested split."
        )

    # The first test decision time defines the training cutoff.
    boundary = frame.iloc[split]["decision_time"]

    candidates = np.arange(split)
    retained = _purged_train(frame, candidates, boundary)

    train = (
        frame.iloc[retained]
        .copy()
        .reset_index(drop=True)
    )

    # Purging changes training rows only.
    test = (
        frame.iloc[split:]
        .copy()
        .reset_index(drop=True)
    )

    info = {
        "split_time": boundary,
        "train_candidates": split,
        "purged_rows": split - len(train),
        "train_rows": len(train),
        "test_rows": len(test),
    }

    return train, test, info


def expanding_cv(train, n_splits=5):
    """Return positional train/validation indices within training data."""

    _check_frame(train)

    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, Integral)
        or n_splits < 2
    ):
        raise ValueError(
            "n_splits must be an integer of at least 2."
        )

    folds = []

    splitter = TimeSeriesSplit(
        n_splits=int(n_splits)
    )

    for candidates, validation in splitter.split(train):
        boundary = train.iloc[
            validation[0]
        ]["decision_time"]

        # Purge again at each fold's validation boundary.
        retained = _purged_train(
            train, candidates, boundary
        )

        folds.append((retained, validation))

    return folds