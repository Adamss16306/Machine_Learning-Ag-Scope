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


def _validated_close(df, period):
    """Validate inputs and return closing prices."""

    if (
        isinstance(period, bool)
        or not isinstance(period, Integral)
        or period <= 0
    ):
        raise ValueError("Period must be a positive integer.")

    missing = {"timestamp", "close"} - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    times = df["timestamp"]

    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError("Timestamps must be sorted and unique.")

    close = pd.to_numeric(
        df["close"], errors="raise"
    ).astype(float)

    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Closing prices must be finite and positive.")

    return close


def build_rsi(df, period=14):
    """Calculate RSI using Wilder-style exponential smoothing."""

    close = _validated_close(df, period)
    result = df.copy()

    # Calculate price changes between consecutive candles.
    change = close.diff()

    # Smooth positive and negative price changes separately.
    gain = change.clip(lower=0).ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    loss = (-change.clip(upper=0)).ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    movement = gain + loss

    # Flat prices have no directional momentum.
    # Keep warm-up values missing.
    result[f"rsi_{period}"] = (
        100 * gain / movement.mask(movement.eq(0))
    ).mask(movement.eq(0), 50)

    return result


def build_distance_sma(df, period=36):
    """Calculate the relative distance from the moving average."""

    close = _validated_close(df, period)
    result = df.copy()

    # Use the current candle and previous completed candles.
    average = close.rolling(
        period,
        min_periods=period,
    ).mean()

    result[f"distance_sma_{period}"] = (
        close - average
    ) / average

    return result


def _validate_window(df, period, columns):
    """Check the period, candle order and required numeric inputs."""

    if isinstance(period, bool) or not isinstance(period, Integral) or period <= 0:
        raise ValueError("Period must be a positive integer.")

    missing = {"timestamp", *columns} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    times = df["timestamp"]
    if times.isna().any() or not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Timestamps must be present, sorted and unique.")

    values = df[columns].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Feature inputs must be finite.")

    return values


def build_volume_relative(df, period=36):
    """Center the completed candle's log volume on its trailing mean."""

    volume = _validate_window(df, period, ["volume"])["volume"]
    if (volume < 0).any():
        raise ValueError("Volume must be nonnegative.")

    result = df.copy()
    log_volume = np.log1p(volume)
    result[f"volume_relative_{period}"] = (
        log_volume - log_volume.rolling(period, min_periods=period).mean()
    )
    return result


def build_atr(df, period=14):
    """Normalize Wilder-smoothed true range by the current closing price."""

    prices = _validate_window(df, period, ["high", "low", "close"])
    high, low, close = prices["high"], prices["low"], prices["close"]
    if (prices <= 0).any().any() or not close.between(low, high).all():
        raise ValueError("Prices must be positive with low <= close <= high.")

    result = df.copy()
    previous_close = close.shift(1)
    # The first candle has no previous close, so its range is high - low.
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    result[f"atr_{period}"] = true_range.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean() / close
    return result


FEATURE_BUILDERS = {
    "simple_return": build_simple_return,
    "candle_body": build_candle_body,
    "volatility": build_volatility,
    "rsi": build_rsi,
    "distance_sma": build_distance_sma,
    "volume_relative": build_volume_relative,
    "atr": build_atr,
}


def build_feature(df, feature_name, period):
    """Build a registered feature for an experiment."""

    if feature_name not in FEATURE_BUILDERS:
        raise ValueError(f"Unknown feature: {feature_name}")

    return FEATURE_BUILDERS[feature_name](df, period=period)