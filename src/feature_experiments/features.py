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
        raise ValueError("Period must be a positive integer.")

    result = df.copy()
    times = result["timestamp"]

    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError("Timestamps must be sorted and unique.")

    close = pd.to_numeric(result["close"], errors="raise")

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")

    result[f"simple_return_{period}"] = (
        close / close.shift(period) - 1
    )

    return result


def build_candle_body(df, period=1):
    """Calculate the signed candle body-to-range ratio."""

    if period != 1:
        raise ValueError("Candle body only supports period 1.")

    result = df.copy()

    body = result["close"] - result["open"]
    candle_range = result["high"] - result["low"]

    result["candle_body_1"] = (
        body / candle_range.replace(0, np.nan)
    ).fillna(0.0)

    return result

def build_volatility(df, period=36):
    """Calculate rolling volatility of log returns."""

    if (
        isinstance(period, bool)
        or not isinstance(period, Integral)
        or period <= 0
    ):
        raise ValueError("Period must be a positive integer.")

    result = df.copy()

    times = result["timestamp"]

    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError("Timestamps must be sorted and unique.")

    close = pd.to_numeric(result["close"], errors="raise")

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")

    log_returns = np.log(close).diff()

    result[f"volatility_{period}"] = (
        log_returns.rolling(
            window=period,
            min_periods=period
        ).std(ddof=0)
    )

    return result

FEATURE_BUILDERS = {
    "simple_return": build_simple_return,
    "candle_body": build_candle_body,
    "volatility": build_volatility,
}


def build_feature(df, feature_name, period):
    """Build a registered feature for an experiment."""

    if feature_name not in FEATURE_BUILDERS:
        raise ValueError(f"Unknown feature: {feature_name}")

    return FEATURE_BUILDERS[feature_name](df, period=period)