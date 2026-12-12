"""Create calendar-based direction labels for silver prices."""

from numbers import Integral

import numpy as np
import pandas as pd


def add_targets(df, horizons=(1, 7, 30), *, bar_duration="4h"):
    """Add labels and outcome times without changing the original data.

    Expects completed candles with timezone-aware opening timestamps.
    Unknown future outcomes remain missing.
    """

    # These columns are needed to calculate the labels.
    missing = {"timestamp", "close"} - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Horizons must be positive whole days without duplicates.
    horizons = tuple(horizons)

    if not horizons or any(
        isinstance(h, bool)
        or not isinstance(h, Integral)
        or h <= 0
        for h in horizons
    ):
        raise ValueError(
            "Horizons must be positive integer calendar days."
        )

    if len(set(horizons)) != len(horizons):
        raise ValueError("Horizons must be unique.")

    # The current dataset contains four-hour candles.
    duration = pd.Timedelta(bar_duration)

    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError(
            "bar_duration must be a positive fixed duration."
        )

    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
        raise ValueError(
            "Use timezone-aware datetimes from load_data first."
        )

    # Work on a copy and keep all timestamps in UTC.
    result = df.copy()
    result["timestamp"] = result["timestamp"].dt.tz_convert("UTC")

    times = pd.DatetimeIndex(result["timestamp"])

    # Searching by time requires sorted, unique timestamps.
    if (
        times.hasnans
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError(
            "Timestamps must be present, sorted, and unique."
        )

    # Invalid prices cannot be used to calculate labels.
    close = pd.to_numeric(
        result["close"], errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError(
            "Closing prices must be finite and positive."
        )

    # The source timestamp marks the open, so add the candle duration.
    decision_times = times + duration
    result["decision_time"] = decision_times

    for horizon in horizons:
        requested = decision_times + pd.Timedelta(
            days=int(horizon)
        )

        # Find the first available close at or after the requested time.
        # Using timestamps handles weekends and gaps.
        positions = decision_times.searchsorted(
            requested, side="left"
        )

        known = positions < len(result)
        rows = np.flatnonzero(known)

        # Leave outcomes missing when their future candle is unavailable.
        labels = pd.array(
            [pd.NA] * len(result), dtype="Int64"
        )

        # Higher price = 1; lower or equal price = 0.
        labels[rows] = (
            close[positions[known]] > close[known]
        ).astype(int)

        # Store when each outcome becomes known for later purging.
        target_times = pd.array(
            [pd.NaT] * len(result),
            dtype="datetime64[ns, UTC]",
        )

        target_times[rows] = decision_times.take(
            positions[known]
        )

        result[f"label_{horizon}"] = labels
        result[f"target_time_{horizon}"] = target_times

    return result