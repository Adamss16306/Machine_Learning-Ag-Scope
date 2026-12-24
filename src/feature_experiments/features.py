
"""Build individual features for controlled experiments."""

from numbers import Integral

import numpy as np
import pandas as pd


def build_simple_return(df, period=1):
    """Calculate simple return over completed candles."""

    if (
        isinstance(period, bool)
        or not isinstance(period, Integral)
        or period <= 0
    ):
        raise ValueError(
            "Period must be a positive integer."
        )

    result = df.copy()

    times = result["timestamp"]

    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError(
            "Timestamps must be sorted and unique."
        )

    close = pd.to_numeric(
        result["close"],
        errors="raise",
    )

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError(
            "Closing prices must be finite and positive."
        )

    result[f"simple_return_{period}"] = (
        close / close.shift(period) - 1
    )

    return result
